import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from semantic_retrieval.semantic_text_mapper import SemanticTextMapper
from semantic_retrieval.semantic_retrieve_faiss import retrieve_audio

OUTPUT_XLSX = "evaluation_results_audio_only.xlsx"
QUERY_CSV = "queries.csv"

CLASSES = ["drums", "keys"]

text_mapper = SemanticTextMapper(threshold=0.35)

df = pd.read_csv(QUERY_CSV)

y_true = []
y_pred = []
confidence_scores = []

for _, row in df.iterrows():
    query = row["query"]
    gt = row["ground_truth"]

    pred_class, score = text_mapper.map_text_to_class(query)

    if pred_class is None:
        pred_class = "unknown"

    y_true.append(gt)
    y_pred.append(pred_class)
    confidence_scores.append(score)

labels_for_metrics = ["drums", "keys"]

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels_for_metrics
)

precision = precision_score(
    y_true,
    y_pred,
    labels=labels_for_metrics,
    average=None,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    labels=labels_for_metrics,
    average=None,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    labels=labels_for_metrics,
    average=None,
    zero_division=0
)

with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:



    desc_rows = []
    for cls, descs in text_mapper.class_descriptions.items():
        for d in descs:
            desc_rows.append({
                "class": cls,
                "description": d
            })

    pd.DataFrame(desc_rows).to_excel(
        writer,
        sheet_name="class_descriptions",
        index=False
    )

    
    pd.DataFrame({
        "query": df["query"],
        "ground_truth": y_true,
        "predicted_class": y_pred,
        "confidence_score": confidence_scores
    }).to_excel(writer, sheet_name="predictions", index=False)

    
    pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in labels_for_metrics],
        columns=[f"pred_{c}" for c in labels_for_metrics]
    ).to_excel(writer, sheet_name="confusion_matrix")

    
    pd.DataFrame({
        "class": labels_for_metrics,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }).to_excel(writer, sheet_name="metrics", index=False)

print(f"Evaluation saved to {OUTPUT_XLSX}")
