Steps to Implement :

1. Run "python -m venv venv"
2. Run for windows ".\venv\Scripts\activate" , for Linux "source venv/bin/activate"
3. Run "pip -r install .\requiremnets.txt"

-----------------------------------------------------------------------------------------
For building vector database : 

1. Run " python .\build_audio_embedding\build_faiss_index.py " 

Overview

This script builds a vector similarity index for audio files using FAISS.
Each audio file is converted into a fixed-length embedding using an audio-only embedding model, and all embeddings are indexed for fast semantic similarity search. This will store the vectors into "Vector_index" folder .

---------------------------------------------------------------------------------------------

For Testing :

1. Heuristic retrieval test : (only key words matching)
    Run "python test_query.py"

2. Semantic retrieval test : (use few sort learning so for every class 5 samples are given and the semantics or querry are measured with every class of a threshold of 0.35 to map the class )
    Run "python semantic_test_query.py"

----------------------------------------------------------------------------------------------

To get the confustion matrix , i have taken 88 sample querries for drums and 86 querries for keys

Run "python evaluate_and_save_xlsx.py" (uses Semantic retrieval)

Sheet 1: Class descriptions 
Sheet 2: Predictions
Sheet 3: Confusion Matrix
Sheet 4: Metrics (F1 score, recall, precision)