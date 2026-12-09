"""
preprocess.py
-------------
Text cleaning used by BOTH train.py and app.py.
Keeping it in one file guarantees that the text the user types in the web app
is cleaned in exactly the same way as the training data (otherwise predictions
would be unreliable).
"""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Standard English stop words, EXCEPT words that carry sentiment/direction in
# finance ("not profitable", "sales went down", "less than expected" ...).
KEEP_WORDS = {
    "not", "no", "nor", "never", "cannot", "without",
    "down", "up", "off", "over", "under", "less", "more", "against",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS


def clean_text(text: str) -> str:
    """Clean one raw sentence and return a normalised string."""
    text = str(text).lower()                                   # 1. lowercase
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)         # 2. remove URLs
    text = re.sub(r"<[^>]+>", " ", text)                       # 3. remove HTML tags
    text = re.sub(r"\d+(?:[.,]\d+)*\s*%", " pctval ", text)    # 4a. "2.4 %"  -> pctval
    text = re.sub(r"\d+(?:[.,]\d+)*", " numval ", text)        # 4b. any number -> numval
    text = re.sub(r"[^a-z\s]", " ", text)                      # 5. drop punctuation/symbols
    tokens = text.split()                                      # 6. tokenise on whitespace
    tokens = [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]  # 7. stop words
    return " ".join(tokens)


if __name__ == "__main__":
    demo = "The operating margin came down to 2.4 % from 5.7 % ."
    print("RAW  :", demo)
    print("CLEAN:", clean_text(demo))
