"""
Assignment 2 — Build a Vector Database
Domain: Jewelry product catalog (semantic product search for an online jewelry store)

"""

# ── Windows fix ─────────────────────────────────────────────
# On some Windows computers, Smart App Control blocks a file of the "grpc" package,
# and then chromadb fails to import. chromadb only needs grpc for online telemetry
# (not for our local database), so if grpc is blocked we replace that one piece
# with an empty placeholder. On computers where grpc works, nothing changes.
import sys, types
try:
    import grpc  # noqa: F401
except ImportError:
    sys.modules["grpc"] = None
    _otlp = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")

    class OTLPSpanExporter:
        def __init__(self, *args, **kwargs):
            pass

    _otlp.OTLPSpanExporter = OTLPSpanExporter
    sys.modules[_otlp.__name__] = _otlp
# ─────────────────────────────────────────────────────────────

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

#2
ef = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"use_kernels": False},  # Windows fix: don't load the optional "kernels" add-on
)

client = chromadb.Client()
collection = client.create_collection(
    name="jewelry_catalog",
    embedding_function=ef,
)


products = [
    ("Delicate gold chain necklace with a tiny heart pendant, perfect for everyday wear",
     {"category": "necklace", "material": "gold", "price": 249, "style": "minimal"}),
    ("Sterling silver hoop earrings, lightweight and polished to a mirror shine",
     {"category": "earrings", "material": "silver", "price": 129, "style": "classic"}),
    ("Solitaire diamond ring set in white gold, a timeless symbol of commitment",
     {"category": "ring", "material": "white gold", "price": 3200, "style": "luxury"}),
    ("Freshwater pearl drop earrings with a soft natural glow",
     {"category": "earrings", "material": "pearl", "price": 189, "style": "classic"}),
    ("Chunky gold-plated chain bracelet that makes a bold statement",
     {"category": "bracelet", "material": "gold-plated", "price": 159, "style": "bold"}),
    ("Personalized name necklace with letters cut from rose gold",
     {"category": "necklace", "material": "rose gold", "price": 219, "style": "personal"}),
    ("Baby bracelet in sterling silver with a small engraved star charm",
     {"category": "bracelet", "material": "silver", "price": 99, "style": "kids"}),
    ("Men's black titanium band ring, scratch resistant and comfortable",
     {"category": "ring", "material": "titanium", "price": 149, "style": "men"}),
    ("Emerald stud earrings framed by tiny diamonds, deep green sparkle",
     {"category": "earrings", "material": "gold", "price": 890, "style": "luxury"}),
    ("Stackable thin rings set of three in mixed metals",
     {"category": "ring", "material": "mixed", "price": 119, "style": "minimal"}),
    ("Hypoallergenic surgical steel earrings for sensitive ears",
     {"category": "earrings", "material": "steel", "price": 69, "style": "everyday"}),
    ("Vintage-inspired brooch with colored crystals and an antique finish",
     {"category": "brooch", "material": "brass", "price": 89, "style": "vintage"}),
    ("Anklet with tiny shells and beads, made for summer days at the sea",
     {"category": "anklet", "material": "beads", "price": 59, "style": "boho"}),
    ("Birthstone pendant necklace — choose the gem of the month you were born",
     {"category": "necklace", "material": "silver", "price": 179, "style": "personal"}),
    ("Elegant tennis bracelet lined with sparkling cubic zirconia stones",
     {"category": "bracelet", "material": "silver", "price": 299, "style": "evening"}),
    ("Matching gold bridal set: necklace and earrings for the wedding day",
     {"category": "set", "material": "gold", "price": 1450, "style": "bridal"}),
    ("Waterproof stainless steel necklace that does not tarnish in the shower or pool",
     {"category": "necklace", "material": "steel", "price": 99, "style": "everyday"}),
    ("Handmade turquoise beaded bracelet with an earthy, natural look",
     {"category": "bracelet", "material": "turquoise", "price": 79, "style": "boho"}),
]

collection.add(
    documents=[p[0] for p in products],
    metadatas=[p[1] for p in products],
    ids=[f"item{i+1}" for i in range(len(products))],
)
print(f"Collection created with {collection.count()} documents")

#3

queries = [
    "a gift for a newborn",                         # doc says "baby", not "newborn"/"gift"
    "something I can wear while swimming",          # doc says "waterproof", "pool"
    "jewelry for someone allergic to metal",        # doc says "hypoallergenic", "sensitive ears"
    "an engagement proposal",                       # doc says "commitment", "solitaire"
    "accessories for a beach vacation",             # doc says "summer", "sea", "shells"
]

for query in queries:
    results = collection.query(
        query_texts=[query],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )
    print(f"\n🔍 Query: '{query}'")
    print("-" * 70)
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"  Distance: {dist:.4f}  |  {doc[:70]}...")
        print(f"  Metadata: {meta}")

# ---------------------------------------------------------------
# BONUS — semantic search + metadata filter (useful for a real store)
# ---------------------------------------------------------------
print("\n🎁 Bonus: 'a romantic gift' — only items under 300")
print("-" * 70)
bonus = collection.query(
    query_texts=["a romantic gift"],
    n_results=3,
    where={"price": {"$lt": 300}},
    include=["documents", "distances"],
)
for doc, dist in zip(bonus["documents"][0], bonus["distances"][0]):
    print(f"  Distance: {dist:.4f}  |  {doc[:70]}...")


#4

ANALYSIS = """
ANALYSIS
1. The most relevant results came from "a gift for a newborn": the baby bracelet
   ranked first with a distance of 0.4608, far ahead of the second result (0.5878),
   so the model clearly separated the right product from the rest.
2. This was also a surprisingly good match, because the words "gift" and "newborn"
   do not appear in that document at all; the model understood that "newborn" means "baby".
3. Another surprising match was "jewelry for someone allergic to metal", which found
   the hypoallergenic earrings (0.4812) without using the words "hypoallergenic" or "sensitive".
4. Likewise, "accessories for a beach vacation" found the shell anklet (0.5883),
   although its description says "summer" and "sea", not "beach" or "vacation".
5. The weakest query was "an engagement proposal": the diamond ring ranked first,
   but with a high distance (0.7388), and an unrelated baby bracelet appeared third.
6. Looking at all the results, the correct matches were usually below 0.60,
   while weaker or unrelated matches were mostly above 0.65.
7. Therefore, I would use a threshold of about 0.60: a distance below 0.60 is relevant,
   and above 0.70 is probably not relevant.
8. This shows that semantic search finds documents by meaning, which a simple
   keyword search could not do.
"""

print(ANALYSIS)