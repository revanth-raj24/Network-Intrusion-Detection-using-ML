import os
import pandas as pd
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "KDDTrain+.csv")

COLUMNS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent",
    "hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label"
]

def download_dataset():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    print("Downloading dataset...")
    try:
        # Create a request with User-Agent header to avoid blocking
        req = urllib.request.Request(
            DATA_URL,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        )
        # Open the URL and read the data
        with urllib.request.urlopen(req) as response:
            df = pd.read_csv(response, header=None, names=COLUMNS, sep=',')
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"Dataset saved to {OUTPUT_FILE}")
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.reason}")
        print(f"Failed to download from: {DATA_URL}")
        print("\nAlternative: You can manually download the dataset from:")
        print("https://www.kaggle.com/datasets/hassan06/nslkdd")
        print("or")
        print("https://github.com/defcom17/NSL_KDD")
        raise
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

if __name__ == "__main__":
    download_dataset()
