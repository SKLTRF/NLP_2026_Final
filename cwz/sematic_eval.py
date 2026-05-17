import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# MODEL_NAME = "moka-ai/m3e-base"
MODEL_NAME = "shibing624/text2vec-base-chinese"

INPUT_FILE = "test3_result.csv"
OUTPUT_FILE = "semantic_eval_results.csv"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

df = pd.read_csv(INPUT_FILE)

similarities = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    original = str(row["original_sentence"])
    generated = str(row["generated_sentence"])

    emb1 = model.encode(original)
    emb2 = model.encode(generated)

    sim = cosine_similarity([emb1], [emb2])[0][0]

    similarities.append(sim)

df["semantic_similarity"] = similarities

print("\\nAverage Semantic Similarity:")
print(sum(similarities) / len(similarities))

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Saved to {OUTPUT_FILE}")
