import pandas as pd
import os

# 🔹 Get base directory (directory where this script is located)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 🔹 Define paths (robust)
train_path = os.path.join(BASE_DIR, "../data/CMAPSSData/train_FD001.txt")
save_path = os.path.join(BASE_DIR, "../data/train_FD001_processed.csv")


# 🔹 Function 1: Load Data
def load_data(path):
    cols = ['unit', 'cycle'] + \
           [f'op_setting_{i}' for i in range(1, 4)] + \
           [f'sensor_{i}' for i in range(1, 22)]

    # Read file
    df = pd.read_csv(path, sep=' ', header=None)

    # Drop empty columns (caused by extra spaces)
    df = df.dropna(axis=1)

    # Assign column names
    df.columns = cols

    return df


# 🔹 Function 2: Add Remaining Useful Life (RUL)
def add_rul(df):
    rul = df.groupby('unit')['cycle'].max().reset_index()
    rul.columns = ['unit', 'max_cycle']

    df = df.merge(rul, on='unit')
    df['RUL'] = df['max_cycle'] - df['cycle']

    return df


# 🔹 Function 3: Save Processed Data
def save_processed(df, path):
    df.to_csv(path, index=False)


# 🔹 MAIN BLOCK
if __name__ == "__main__":
    print("🔄 Loading data...")
    print(f"Path: {train_path}")

    # Check if file exists before loading
    if not os.path.exists(train_path):
        print("❌ ERROR: File not found!")
        print("👉 Please check your dataset path.")
        exit()

    df = load_data(train_path)

    print("⚙️ Processing RUL...")
    df = add_rul(df)

    print("💾 Saving processed file...")
    save_processed(df, save_path)

    print("✅ Processing done successfully!")