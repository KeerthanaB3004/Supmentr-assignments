import pandas as pd

# FULL PATH to your file
file_path = r"C:\Users\keert\OneDrive\Desktop\Supmentr-assignments\April_Assignmants\3rd_april\liar_dataset\train.tsv"

# Load TSV
df = pd.read_csv(file_path, sep="\t", header=None)

# Select text + label
df = df[[2, 1]]
df.columns = ["text", "label"]

# Convert labels
def convert_label(x):
    if x in ["true", "mostly-true"]:
        return 1
    else:
        return 0

df["label"] = df["label"].apply(convert_label)

# Save in same folder
df.to_csv("liar_test.csv", index=False)

print("✅ liar_test.csv created!")