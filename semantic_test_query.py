from semantic_retrieval.semantic_retrieve_faiss import retrieve_audio

query = "give me drum samples"

print(f"Query: {query}")
results = retrieve_audio(query)

print("Results:")
for r in results:
    print(" ", r)
