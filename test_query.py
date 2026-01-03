from heuristic_retrieval.retrieve_faiss import retrieve_audio

query = "give some keys samples"
results = retrieve_audio(query)

print(f"Query: {query}")
print("Results:")
for r in results:
    print(" ", r)
