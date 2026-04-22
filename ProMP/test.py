# Check what demos were used for this model
import pandas as pd
from pathlib import Path

# Load the KPCA CSV to see what went into this model
df = pd.read_csv("ProMP/kpca_anova_input.csv")

# Filter for User1, letter task, class_id "Task A"
user1_A = df[(df['user_id'] == 'user1') & 
             (df['task_id'] == 'letter') & 
             (df['class_id'] == 'Task A')]

print(f"Number of User1 'Task A' demonstrations: {len(user1_A)}")
print("\nPaths:")
print(user1_A['path'].tolist())