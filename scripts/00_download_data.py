#!/usr/bin/env python3
"""Download and verify all public ProteomeXchange/PRIDE, Zenodo, UniProt, and MHCflurry inputs.

Usage:
    python3 scripts/00_download_data.py --data-dir ./data/external
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import resolve_data_dir  # noqa: E402

UA = {"User-Agent": "erap-immunopeptidome-deposit/1.0"}

ZENODO_RECORDS = {
    "3833697": "zenodo_3833697",  # Venema Birdshot SILAC DK1G8 Rep 1
    "3833784": "zenodo_3833784",  # Venema Birdshot SILAC DK1G8 Rep 2
    "3833778": "zenodo_3833778",  # Venema Birdshot SILAC W6/32 Rep 1
    "3833791": "zenodo_3833791",  # Venema Birdshot SILAC W6/32 Rep 2
    "4268347": "zenodo_4268347",  # Birdshot LCL CytoSNP-850K isogenicity array
}

UNIPROT_URL = (
    "https://rest.uniprot.org/uniprotkb/stream"
    "?format=fasta&query=(proteome:UP000005640)+AND+(reviewed:true)"
)

PRIDE_TARGETS = {
    "PXD012348": {
        "subdir": "PXD012348",
        "direct_names": {"samplelist.txt"},
        "zip_members": {
            "combined.zip": {
                "combined/txt/peptides.txt": "peptides.txt",
                "combined/txt/summary.txt": "summary.txt",
                "combined/txt/parameters.txt": "parameters.txt",
            }
        },
    },
    "PXD066752": {
        "subdir": "PXD066752",
        "direct_names": {"report.pr_matrix.tsv", "sdrf.tsv", "key_ERAP1_allotypes.xlsx"},
    },
    "PXD056426": {
        "subdir": "PXD056426",
        "direct_names": {"Search_results_DIA.tsv", "Raw_file_list.xlsx"},
    },
    "PXD008500": {
        "subdir": "PXD008500_txt",
        "direct_names": {"peptides-ERAP2-18-5-17.xlsx", "PXD008500_community_annotated.sdrf.tsv"},
        "zip_members": {
            "SEARCH.zip": {
                "txt/peptides.txt": "peptides.txt",
                "txt/summary.txt": "summary.txt",
                "txt/parameters.txt": "parameters.txt",
            }
        },
    },
    "PXD007679": {
        "subdir": "PXD007679_txt",
        "direct_names": {"peptides-A29_all_runs.xlsx", "PXD007679_community_annotated.sdrf.tsv"},
        "zip_members": {
            "SEARCH.zip": {
                "txt/peptides.txt": "peptides.txt",
                "txt/summary.txt": "summary.txt",
            }
        },
        "rar_archive": "50198-50206-A29-Lopez-DC-18-12-16.rar",
    },
    "PXD085470": {
        "subdir": "PXD085470_aranha2026",
        "direct_names": {
            "HAP1_WT_Untreated.csv",
            "HAP1_WT_IFNg.csv",
            "ERAPKO_untreated.csv",
            "ERAPKO_IFNg.csv",
        },
    },
}


def http_get_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_md5 is None or file_md5(dest) == expected_md5:
            print(f"[skip] {dest.name} ({dest.stat().st_size:,} bytes)")
            return
    print(f"[get ] {dest.name} <- {url}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)
    if expected_md5:
        got = file_md5(tmp)
        if got != expected_md5:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 mismatch on {dest.name}: {got} != {expected_md5}")
    tmp.replace(dest)


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _range_get(url: str, start: int, end: int | None = None) -> bytes:
    rng = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers={"Range": rng, **UA})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def _zip_entries(url: str):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers["Content-Length"])
    tail = _range_get(url, max(0, total - (1 << 16)))
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError(f"Missing ZIP EOCD at {url}")
    cen_size, cen_off = struct.unpack("<II", tail[pos + 12 : pos + 20])
    loc = tail.rfind(b"PK\x06\x07")
    if cen_off == 0xFFFFFFFF or cen_size == 0xFFFFFFFF or loc >= 0:
        eocd64_off = struct.unpack("<Q", tail[loc + 8 : loc + 16])[0]
        head = _range_get(url, eocd64_off, eocd64_off + 55)
        cen_size, cen_off = struct.unpack("<QQ", head[40:56])
    cen = _range_get(url, cen_off, cen_off + cen_size - 1)
    i = 0
    while i + 46 <= len(cen) and cen[i : i + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cen[i + 10 : i + 12])[0]
        csize, usize = struct.unpack("<II", cen[i + 20 : i + 28])
        n_len, x_len, c_len = struct.unpack("<HHH", cen[i + 28 : i + 34])
        offset = struct.unpack("<I", cen[i + 42 : i + 46])[0]
        name = cen[i + 46 : i + 46 + n_len].decode("utf-8", "replace")
        extra = cen[i + 46 + n_len : i + 46 + n_len + x_len]
        j = 0
        while j + 4 <= len(extra):
            hid, hsize = struct.unpack("<HH", extra[j : j + 4])
            body = extra[j + 4 : j + 4 + hsize]
            if hid == 0x0001 and len(body) >= 16:
                pos_ex = 0
                if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF:
                    usize, csize = struct.unpack("<QQ", body[:16])
                    pos_ex = 16
                if offset == 0xFFFFFFFF and pos_ex + 8 <= len(body):
                    offset = struct.unpack("<Q", body[pos_ex : pos_ex + 8])[0]
            j += 4 + hsize
        yield {"name": name, "method": method, "csize": csize, "usize": usize, "offset": offset}
        i += 46 + n_len + x_len + c_len


def extract_remote_zip_member(url: str, member: str, out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[skip] {out_path.name} ({out_path.stat().st_size:,} bytes)")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hit = next((e for e in _zip_entries(url) if e["name"].endswith(member)), None)
    if hit is None:
        raise RuntimeError(f"Member '{member}' not found in {url}")
    head = _range_get(url, hit["offset"], hit["offset"] + 29)
    n_len, x_len = struct.unpack("<HH", head[26:30])
    data_start = hit["offset"] + 30 + n_len + x_len
    payload = _range_get(url, data_start, data_start + hit["csize"] - 1)
    raw = payload if hit["method"] == 0 else zlib.decompress(payload, -zlib.MAX_WBITS)
    out_path.write_bytes(raw)
    print(f"[zip ] extracted {out_path.name} ({len(raw):,} bytes)", flush=True)


def pride_file_map(accession: str) -> dict[str, str]:
    files = http_get_json(f"https://www.ebi.ac.uk/pride/ws/archive/v3/projects/{accession}/files")
    out = {}
    for entry in files:
        fname = entry.get("fileName") or ""
        locs = entry.get("publicFileLocations") or []
        https_url = next((l["value"] for l in locs if str(l.get("value", "")).startswith("https://")), None)
        if not https_url:
            ftp_url = next((l["value"] for l in locs if str(l.get("value", "")).startswith("ftp://")), None)
            if ftp_url:
                https_url = ftp_url.replace("ftp://", "https://", 1)
        if fname and https_url:
            out[fname] = https_url
    return out


def fetch_zenodo(data_dir: Path) -> None:
    for rec_id, subdir in ZENODO_RECORDS.items():
        meta = http_get_json(f"https://zenodo.org/api/records/{rec_id}")
        for f in meta.get("files", []):
            key = f["key"]
            url = f["links"]["self"]
            cs = str(f.get("checksum", ""))
            md5 = cs.split("md5:")[1] if cs.startswith("md5:") else None
            download_file(url, data_dir / subdir / key, expected_md5=md5)


def fetch_pride(data_dir: Path, include_rar: bool) -> None:
    for acc, cfg in PRIDE_TARGETS.items():
        print(f"=== PRIDE {acc}", flush=True)
        fmap = pride_file_map(acc)
        dest_dir = data_dir / cfg["subdir"]
        for name in cfg.get("direct_names", ()):
            if name in fmap:
                download_file(fmap[name], dest_dir / name)
        for zname, members in cfg.get("zip_members", {}).items():
            if zname in fmap:
                for member, local_name in members.items():
                    extract_remote_zip_member(fmap[zname], member, dest_dir / local_name)
        rar_name = cfg.get("rar_archive")
        if rar_name and include_rar and rar_name in fmap:
            rar_dest = data_dir / "PXD007679_rar" / rar_name
            download_file(fmap[rar_name], rar_dest)
            tx_dir = data_dir / "PXD007679_txt_transduction"
            tx_dir.mkdir(parents=True, exist_ok=True)
            unrar = shutil.which("unrar")
            if unrar and not (tx_dir / "peptides.txt").exists():
                subprocess.run(
                    [unrar, "e", "-o+", str(rar_dest), "*peptides.txt", "*summary.txt", str(tx_dir) + "/"],
                    check=True,
                )


def fetch_reference(data_dir: Path) -> None:
    ref_dir = data_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    fasta = ref_dir / "human_reviewed_canonical.fasta"
    if not fasta.exists() or fasta.stat().st_size == 0:
        download_file(UNIPROT_URL, fasta)
    dl_cli = shutil.which("mhcflurry-downloads")
    if dl_cli:
        subprocess.run([dl_cli, "fetch", "data_curated", "models_class1_presentation"], check=False)


def verify_inventory(data_dir: Path) -> None:
    required = [
        data_dir / "zenodo_3833697" / "P1146_Elutie_set_1_HLA-A29_2400_2402_abc_SILAC_Phe10_en_Tyr10_Percolator_PeptideGroups.txt",
        data_dir / "zenodo_3833784" / "P1146_Elutie_set_2_HLA-A29_2421_2423_abc_SILAC_Phe10_en_Tyr10_Percolator_PeptideGroups.txt",
        data_dir / "zenodo_3833778" / "P1146_Elutie_set_1_W6_32_2403_2405_abc_SILAC_Phe10_en_Tyr10_Percolator_PeptideGroups.txt",
        data_dir / "zenodo_3833791" / "P1146_Elutie_set_2_W6_32_2424_2426_abc_SILAC_Phe10_en_Tyr10_Percolator_PeptideGroups.txt",
        data_dir / "PXD012348" / "peptides.txt",
        data_dir / "PXD066752" / "report.pr_matrix.tsv",
        data_dir / "PXD056426" / "Search_results_DIA.tsv",
        data_dir / "PXD056426" / "Raw_file_list.xlsx",
        data_dir / "PXD008500_txt" / "peptides.txt",
        data_dir / "PXD007679_txt" / "peptides.txt",
        data_dir / "PXD007679_txt_transduction" / "peptides.txt",
        data_dir / "PXD085470_aranha2026" / "HAP1_WT_Untreated.csv",
        data_dir / "PXD085470_aranha2026" / "HAP1_WT_IFNg.csv",
        data_dir / "PXD085470_aranha2026" / "ERAPKO_untreated.csv",
        data_dir / "PXD085470_aranha2026" / "ERAPKO_IFNg.csv",
    ]
    manifest = {}
    missing = []
    for p in required:
        if not p.exists() or p.stat().st_size == 0:
            missing.append(str(p.relative_to(data_dir)))
        else:
            manifest[str(p.relative_to(data_dir))] = {
                "bytes": p.stat().st_size,
                "sha256": file_sha256(p),
            }
    (data_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2))
    print(f"Verified {len(manifest)}/{len(required)} required cohort files.")
    if missing:
        raise FileNotFoundError(f"Missing required files under data_dir: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-rar", action="store_true", help="Skip 8.1 GB PXD007679 RAR download if already extracted")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    if not args.verify_only:
        fetch_reference(data_dir)
        fetch_zenodo(data_dir)
        fetch_pride(data_dir, include_rar=not args.skip_rar)
    verify_inventory(data_dir)


if __name__ == "__main__":
    main()
