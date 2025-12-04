# --- Imports and Setup ---
import os
import numpy as np
import pandas as pd

# Feature Engineering
from textstat import textstat #https://pypi.org/project/textstat/
from morphemes import Morphemes #https://pypi.org/project/morphemes/
from wordtangible import word_concreteness
import nltk
from nltk.corpus import cmudict
from nltk.corpus import wordnet as wn
import spacy



nlp = spacy.load("en_core_web_sm")
nltk.download('cmudict')
d = cmudict.dict()
os.makedirs("./data/morphemes", exist_ok=True)
m = Morphemes("./data/morphemes")



CACHE_PATH = "dataset/morpheme_cache.csv"

# Load cache if exists
if os.path.exists(CACHE_PATH):
    morpheme_cache = pd.read_csv(CACHE_PATH)
    morpheme_cache_dict = dict(zip(morpheme_cache["word"], morpheme_cache["morpheme_count"]))
else:
    morpheme_cache = pd.DataFrame(columns=["word", "morpheme_count"])
    morpheme_cache_dict = {}



                    # --- Functions for Adding phoneme, morpheme, and lemma-level features ---
def phonemes_count(word):
    try:
        return len(d[word][0])
    except:
        return 1


def morpheme_count(word):

    # Check local dict first
    if word in morpheme_cache_dict:
        return morpheme_cache_dict[word]

    # If not cached, parse it
    try:
        result = m.parse(word)
        count = int(result.get("morpheme_count", 1))
    except Exception:
        count = 1

    # Add to cache 
    morpheme_cache_dict[word] = count
    morpheme_cache.loc[len(morpheme_cache)] = [word, count]

    # Periodically save 
    if len(morpheme_cache) % 500 == 0:
        morpheme_cache.drop_duplicates(subset=["word"], inplace=True)
        morpheme_cache.to_csv(CACHE_PATH, index=False)

    return count
 
def get_lemma(word):
    try:
        return nlp(word)[0].lemma_.lower()
    except:
        return word
    
def lemma_level(word):

    lemma = get_lemma(word)
    word_morphs = morpheme_count(word)
    lemma_morphs = morpheme_count(lemma)

    if word_morphs is None or lemma_morphs is None:
        return 0 if word == lemma else 1

    level = word_morphs - lemma_morphs
    if (level == 0 and word != lemma):
        level = 1 

    return max(0, level)


def polysemy_count(word):
    try:
        return len(wn.synsets(word))   
    except:
        return 1
    
def concreteness_score(word):
    try:
        return word_concreteness(word)  
    except:
        return 3.0
              
                                        # --- Add Features ---
def feature_engineering(df, mrc):
    print("\n--- Adding Features ---")

    print("\nAdding length feature")
    df["length"] = df["word"].apply(len).astype("Int64")

    print("\nAdding log_freq feature")
    df["log_freq"] = np.log10(df["count"])

    print("\nAdding syllables feature")
    df["syllable_count"] = df["word"].apply(textstat.syllable_count).astype("Int64")

    print("\nAdding morphemes feature")
    df["morpheme_count"] = df["word"].apply(morpheme_count).astype("Int64")

    print("\nAdding phonemes feature")
    df["phoneme_count"] = df["word"].apply(phonemes_count).astype("Int64")

    print("\nAdding lemma_level feature")
    df["lemma_level"] = df["word"].apply(lemma_level).astype("Int64")

    print("\nAdding polysemy count")
    df["polysemy_count"] = df["word"].apply(polysemy_count).astype("Int64")

    print("\nAdding concreteness score")
    df["concreteness_score"] = df["word"].apply(concreteness_score)

    # ---------- MRC features (mapped via lookup dicts) ----------
    word_lower = df["word"].astype(str).str.lower()

    # Make sure MRC word column is lowercase
    mrc_words = mrc["Word"].astype(str).str.lower()

    print("\nAdding age of acquisition rating")
    aoa_lookup = dict(zip(mrc_words, mrc["Age of Acquisition Rating"]))
    df["aoa_rating"] = word_lower.map(aoa_lookup)

    print("Adding familiarity rating")
    fam_lookup = dict(zip(mrc_words, mrc["Familiarity"]))
    df["familiarity_score"] = word_lower.map(fam_lookup)

    print("Adding imageability rating")
    imag_lookup = dict(zip(mrc_words, mrc["Imageability"]))
    df["imageability_score"] = word_lower.map(imag_lookup)
    # ------------------------------------------------------------

    # ---------- Drop rows with missing values in key features ----------
    cols_to_require = [
        "length", "log_freq", "syllable_count", "morpheme_count",
        "phoneme_count", "lemma_level", "polysemy_count",
        "concreteness_score", "aoa_rating",
        "familiarity_score", "imageability_score"
    ]

    print("\nDropping rows with missing values in key features...")
    before = len(df)
    df = df.dropna(subset=cols_to_require).reset_index(drop=True)
    after = len(df)
    print(f"Removed {before - after} rows with missing feature values.")
    # -------------------------------------------------------------------

    print("\nAll Features Added")

    return df