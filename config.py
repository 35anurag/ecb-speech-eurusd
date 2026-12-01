from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# --- Data ---
ECB_CSV_URL = "https://www.ecb.europa.eu/press/key/shared/data/all_ECB_speeches.csv"
START_DATE = "2015-01-01"        
MAX_SPEECHES = 300               
PRICE_TICKER = "EURUSD=X"        

# --- LLM scoring ---
LLM_BASE_URL = None
LLM_MODEL = ""
MAX_CHARS = 15000                # long speeches are cut to this length (using ~6000 for small local models)

# --- Signals ---
SURPRISE_WINDOW = 5              # "recent tone" = average of the previous N speeches

# --- Backtest ---
THRESHOLD = 0.3                  
HOLD_DAYS = 1                    
COST_PIPS = 1.0                  
PIP = 0.0001
N_RANDOM = 1000                  
SEED = 42
