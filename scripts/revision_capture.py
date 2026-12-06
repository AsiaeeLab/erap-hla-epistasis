"""Read the frozen cohort design from an original cache or its compressed deposit copy."""
import gzip
import pickle


def load_capture(path):
    stream = path.open("rb") if path.exists() else gzip.open(str(path) + ".gz", "rb")
    with stream as handle:
        return pickle.load(handle)
