"""Entity pools and entity-swapping augmentation (Generalisation Level 1).

The original Lab 4 model only ever saw 4 person names, 6 places and
3 objects, so it memorised specific words instead of roles. Level 1
fixes that at the data level: during training, every person / place /
object in a bAbI story is consistently replaced with a name sampled
from a large pool, so the model is forced to learn "whoever picked up
the object, answer where that person is" instead of "Mary means
kitchen".

Two pools per entity type:
  TRAIN pools    - entities the generalised model may see in training.
                   Includes Pakistani names (Awais, Maaz, Abbas, Laiba,
                   Abdul) and everyday places (library, university,
                   park, lt1..lt5 lecture theatres).
  HELD-OUT pools - entities that NEVER appear in any training data.
                   They exist only for the unseen-entity test set, the
                   honest measure of generalisation to new words.

Template rewrites: bAbI only says "Mary moved to the kitchen" and
"Mary picked up the apple". Real stories also say "Awais is in the
library" and "Awais has the book", so augmentation rewrites some
sentences into those equivalent patterns (same meaning, same answer).

Everything here is pure Python: no TensorFlow needed to build or test
the augmented data.
"""

import random
import re

# ---------------------------------------------------------------- pools
# All entries are single lowercase tokens. The generalised tokenizer
# joins hyphenated codes ("LT-3" -> "lt3") so lecture theatres are one
# token, matching lt1..lt5 below.

TRAIN_PERSONS = [
    # original bAbI names, kept so the original test stays in-distribution
    "mary", "john", "daniel", "sandra",
    # Pakistani names (Abdul's classmates included on purpose)
    "awais", "maaz", "abbas", "laiba", "abdul", "ahmed", "ali",
    "fatima", "ayesha", "bilal", "hassan", "zainab", "maryam",
    "usman", "hamza", "iqra", "noor", "sara", "imran", "kamran",
    "nadia", "rabia", "shahid", "tariq", "umar", "yasir", "zoya",
    "arslan", "hira", "mahnoor", "khadija", "talha", "danish",
    # wider international names
    "emma", "liam", "olivia", "noah", "ava", "sophia", "lucas",
    "mia", "ethan", "isabella", "mason", "harper", "logan", "ella",
    "james", "benjamin", "henry", "alexander", "charlotte", "amelia",
    "evelyn", "abigail", "priya", "arjun", "wei", "mei", "yuki",
    "kenji", "fatou", "kwame", "amina", "ivan", "olga", "pierre",
    "marie", "carlos", "lucia", "ahmad", "hussain", "zain", "alina",
]

HELDOUT_PERSONS = [
    "sana", "waleed", "shanza", "faisal", "mehwish", "adnan",
    "bushra", "saad", "nimra", "hamid", "laraib", "shoaib",
    "greta", "mateo", "freya", "dmitri", "ingrid", "tomasz",
    "aiko", "ren", "seher", "omari", "nyla", "soren",
]

TRAIN_PLACES = [
    # original bAbI places
    "bathroom", "bedroom", "garden", "hallway", "kitchen", "office",
    # everyday places, including Abdul's acceptance-story places
    "library", "university", "park", "lt1", "lt2", "lt3", "lt4", "lt5",
    "school", "college", "hospital", "market", "bazaar", "station",
    "airport", "hotel", "restaurant", "cafe", "gym", "playground",
    "beach", "forest", "mountain", "river", "lake", "village",
    "classroom", "laboratory", "auditorium", "cafeteria", "hostel",
    "dormitory", "balcony", "terrace", "garage", "basement", "attic",
    "corridor", "lobby", "pharmacy", "bakery", "workshop", "studio",
    "canteen", "courtyard", "rooftop", "warehouse",
]

HELDOUT_PLACES = [
    "mosque", "stadium", "cinema", "museum", "theatre", "zoo",
    "aquarium", "lighthouse", "castle", "palace", "temple", "church",
    "observatory", "planetarium", "greenhouse", "vineyard",
]

TRAIN_OBJECTS = [
    # original bAbI objects
    "apple", "football", "milk",
    # everyday objects, including Abdul's acceptance-story objects
    "book", "racket", "notebook", "pencil", "laptop", "phone",
    "keys", "wallet", "bag", "bottle", "umbrella", "watch",
    "camera", "guitar", "violin", "trumpet", "chess", "cards",
    "dice", "toy", "ball", "bat", "glove", "helmet", "jacket",
    "shoes", "hat", "scarf", "ring", "necklace", "coin", "stamp",
]

HELDOUT_OBJECTS = [
    "telescope", "microscope", "saxophone", "trombone", "accordion",
    "banjo", "harmonica", "typewriter", "calculator", "compass",
    "binoculars", "suitcase",
]

ORIGINAL_PERSONS = ["mary", "john", "daniel", "sandra"]
ORIGINAL_PLACES = ["bathroom", "bedroom", "garden", "hallway",
                   "kitchen", "office"]
ORIGINAL_OBJECTS = ["apple", "football", "milk"]

for _train, _held in [(TRAIN_PERSONS, HELDOUT_PERSONS),
                      (TRAIN_PLACES, HELDOUT_PLACES),
                      (TRAIN_OBJECTS, HELDOUT_OBJECTS)]:
    assert len(_train) == len(set(_train)), "duplicate in train pool"
    assert len(_held) == len(set(_held)), "duplicate in held-out pool"
    assert not set(_train) & set(_held), "train/held-out pool overlap"

# ------------------------------------------------------------- tokenizer
_TOKEN_RE = re.compile(r"[a-z0-9]+|[.?!]")
_HYPHEN_CODE_RE = re.compile(r"([a-z]+)-(\d+)")


def tokenize(text: str) -> list:
    """Generalised tokenizer: like the original, plus hyphenated codes
    such as LT-3 become the single token lt3."""
    text = _HYPHEN_CODE_RE.sub(r"\1\2", text.lower())
    return _TOKEN_RE.findall(text)


# --------------------------------------------------------- template rules
_MOVE_RE = re.compile(
    r"^(mary|john|daniel|sandra) "
    r"(moved|went back|went|journeyed|travelled) to the "
    r"(bathroom|bedroom|garden|hallway|kitchen|office)\.$"
)
_PICKUP_RE = re.compile(
    r"^(mary|john|daniel|sandra) "
    r"(picked up|got|took|grabbed) the (apple|football|milk)( there)?\.$"
)


def swap_sample(sample: dict, rng: random.Random,
                persons=TRAIN_PERSONS, places=TRAIN_PLACES,
                objects=TRAIN_OBJECTS,
                p_is_in: float = 0.4, p_has: float = 0.5,
                p_drop_the: float = 0.2) -> dict:
    """Return a copy of a bAbI sample with every entity consistently
    replaced by a pool entity, plus template rewrites.

    Consistency: the same original entity always maps to the same pool
    entity inside one story, including in the question and the answer,
    so the reasoning chain and the correct answer are preserved.
    """
    person_map = {}
    place_map = {}
    object_map = {}

    def mapped(mapping, original, pool):
        if original not in mapping:
            choices = [p for p in pool if p not in mapping.values()]
            mapping[original] = rng.choice(choices)
        return mapping[original]

    def swap_tokens(text):
        out = []
        for tok in tokenize(text):
            if tok in ORIGINAL_PERSONS:
                out.append(mapped(person_map, tok, persons))
            elif tok in ORIGINAL_PLACES:
                out.append(mapped(place_map, tok, places))
            elif tok in ORIGINAL_OBJECTS:
                out.append(mapped(object_map, tok, objects))
            else:
                out.append(tok)
        return out

    def detokenize(tokens):
        text = " ".join(tokens)
        return text.replace(" .", ".").replace(" ?", "?")

    new_story = []
    for sentence in sample["story"]:
        low = sentence.lower()
        move = _MOVE_RE.match(low)
        pickup = _PICKUP_RE.match(low)
        if move and rng.random() < p_is_in:
            person = mapped(person_map, move.group(1), persons)
            place = mapped(place_map, move.group(3), places)
            the = "" if rng.random() < p_drop_the else "the "
            new_story.append(f"{person} is in {the}{place}.")
        elif pickup and rng.random() < p_has:
            person = mapped(person_map, pickup.group(1), persons)
            obj = mapped(object_map, pickup.group(3), objects)
            the = "" if rng.random() < p_drop_the else "the "
            new_story.append(f"{person} has {the}{obj}.")
        else:
            new_story.append(detokenize(swap_tokens(sentence)))

    return {
        "task": sample["task"],
        "story": new_story,
        "question": detokenize(swap_tokens(sample["question"])),
        "answer": mapped(place_map, sample["answer"], places),
        "supporting": list(sample.get("supporting", [])),
    }
