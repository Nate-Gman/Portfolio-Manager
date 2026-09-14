# ========================================================
# ULTRA PORTFOLIO MANAGER V2.01 (Math-Verified, Performance-Tuned)
# Premium Flet UI with NavigationRail sidebar, DuckDB storage, matplotlib
# charts, Monte Carlo, and a built-in multi-review Math Audit engine that
# re-derives every bookkeeping figure through two independent arithmetic
# paths (float + Decimal) and proves the numbers reconcile on every update.
#
# STANDALONE: this single file runs with zero project dependencies.
# INSTALL: pip install flet pandas numpy yfinance duckdb matplotlib pyarrow openpyxl
# Run: python Portmanv2.py
# ========================================================

import flet as ft
import pandas as pd
import numpy as np
import yfinance as yf
import duckdb
import os, io, base64, time, json, math, re

from pathlib import Path
from datetime import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from decimal import Decimal, getcontext
getcontext().prec = 34

# ========================================================
# STANDALONE INFRASTRUCTURE (no project imports required)
# ========================================================
_PRICE_CACHE = {}          # (ticker, period) -> (fetched_at, DataFrame)
_PRICE_CACHE_TTL = 600.0   # seconds; avoids hammering the network on re-imports

def fetch_daily_data(ticker, period='5y'):
    """Fetch daily OHLCV data for a ticker via yfinance, with retries.

    Standalone replacement for Acquire.DailyData.daily_data. Returns a
    tz-naive DatetimeIndex DataFrame with Open/High/Low/Close/Volume
    columns, or None when the symbol cannot be fetched. Cached in-memory
    for _PRICE_CACHE_TTL seconds so repeated imports don't re-download.
    """
    key = (str(ticker), str(period))
    now = time.time()
    cached = _PRICE_CACHE.get(key)
    if cached is not None and (now - cached[0]) < _PRICE_CACHE_TTL:
        return cached[1]
    df = None
    for attempt in range(3):
        try:
            data = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if data is not None and not data.empty:
                data = data.rename(columns=str.title)
                if data.index.tz is not None:
                    data.index = data.index.tz_localize(None)
                df = data
                break
        except Exception:
            time.sleep(1.0 * (2 ** attempt))
    _PRICE_CACHE[key] = (now, df)
    return df

_FILENAME_DATE_RE = re.compile(r'(?:_|\b|[-])(\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{2})(?=[._-]|\b)')

def _infer_date_from_filename(filename, path=None):
    """Infer a snapshot date from a filename like 'Portfolio_Positions_25-01-26.csv'.

    Tries YYYY-MM-DD then YY-MM-DD patterns; falls back to the file's
    modification time. Positions exports usually carry the as-of date only
    in the filename, so this is required to import them at all.
    """
    m = _FILENAME_DATE_RE.search(filename)
    if m:
        raw = m.group(1)
        try:
            if len(raw) == 10:
                return pd.Timestamp(datetime.strptime(raw, '%Y-%m-%d'))
            yy, mm, dd = raw.split('-')
            return pd.Timestamp(datetime(int(f"20{yy}"), int(mm), int(dd)))
        except ValueError:
            pass
    try:
        if path and os.path.exists(path):
            return pd.Timestamp(os.path.getmtime(path), unit='s')
    except Exception:
        pass
    return pd.Timestamp.now().normalize()

def _find_tickers_file():
    """Locate myTickers.tsv without the config package (standalone)."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "myTickers.tsv",
        here / "tickerLists" / "myTickers.tsv",
        here.parent / "data" / "tickerLists" / "myTickers.tsv",
        Path.cwd() / "myTickers.tsv",
        Path.cwd() / "tickerLists" / "myTickers.tsv",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None

# Money-market / cash-equivalent symbols (no reliable yfinance history).
# They still count toward portfolio value via their snapshot market value.
MONEY_MARKET_FUNDS = {'SPAXX', 'FDRXX', 'FZFXX', 'FZDXX', 'SWVXX', 'VMFXX',
                      'SPRXX', 'VUSXX', 'IMRXX', 'MJLXX'}

# Buy/sell action keywords used to distinguish trade rows from position
# snapshot rows when reconstructing holdings.
_BUY_ACTIONS = {'bought', 'buy', 'reinvest', 'reinvestment', 'bought to open', 'buy to open'}
_SELL_ACTIONS = {'sold', 'sell', 'sold to close', 'sell to close'}

def _safe_float(v, default=0.0):
    """Convert to float, mapping NaN/inf/None to default. Never fabricates."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return f

def _safe_optional_float(v):
    """Like _safe_float but preserves 'unknown' as None instead of 0."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f

class UltraDataEngine:
    def __init__(self):
        try:
            self.conn = duckdb.connect(database="ultra_portfolio_v25.db")
        except Exception:
            self.conn = duckdb.connect()
        self._init_db()
        self.master_df = pd.DataFrame()
        self.holdings = pd.DataFrame()
        self.prices = pd.DataFrame()
        self.returns_series = pd.Series(dtype=float)
        self.equity_series = pd.Series(dtype=float)
        self.total_value = 0.0
        self.total_cost_basis = 0.0
        self.total_gain_loss = 0.0
        self.risk_profile = "Aggressive"
        self.raw_files = {}
        self.import_summary = []
        self.math_audit = []           # list of audit check results (multi-review)
        self._open_position_symbols = set()  # from myTickers.tsv (informational only)
        self._audit_notes = []
        self._load_open_positions()
        # ---- performance: memoization ----
        # _data_version increments whenever holdings/returns change; cached
        # stats and charts are keyed by it so a single import invalidates all
        # stale entries at once (no per-entry TTL bookkeeping).
        self._data_version = 0
        self._stats_cache = {}   # key -> (version, value)
        self._chart_cache = {}   # key -> (version, base64_str)
        self._price_fetch_lock = threading.Lock()

    def _load_open_positions(self):
        """Load current open position symbols from myTickers.tsv (standalone path search).

        The ticker list is INFORMATIONAL ONLY: holdings come from the latest
        imported snapshot (bookkeeping truth). A stale ticker file can no
        longer silently delete positions from the books.
        """
        try:
            my_tickers_path = _find_tickers_file()
            if my_tickers_path is not None:
                df = pd.read_csv(my_tickers_path, sep='\t')
                if 'Symbol' in df.columns:
                    self._open_position_symbols = set(df['Symbol'].dropna().astype(str).tolist())
                elif len(df.columns) > 0:
                    # Try first column as symbol
                    self._open_position_symbols = set(df.iloc[:, 0].dropna().astype(str).tolist())
        except Exception:
            self._open_position_symbols = set()

    RECORD_COLUMNS = ['date','symbol','quantity','price','cost_basis','cost_per_share',
                      'gain_loss','gain_loss_pct','market_value','weight_pct','description',
                      'asset_type','source_file','year','month','quarter','account','action']

    def _init_db(self):
        # Schema mirrors master_df exactly; the old 11-column schema made every
        # INSERT fail silently (17 columns inserted into an 11-column table).
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS records (
                date TIMESTAMP, symbol VARCHAR, quantity DOUBLE, price DOUBLE,
                cost_basis DOUBLE, cost_per_share DOUBLE, gain_loss DOUBLE,
                gain_loss_pct DOUBLE, market_value DOUBLE, weight_pct DOUBLE,
                description VARCHAR, asset_type VARCHAR, source_file VARCHAR,
                year INTEGER, month VARCHAR, quarter VARCHAR, account VARCHAR,
                action VARCHAR
            )
        ''')

    def _persist_records(self):
        """Mirror master_df into DuckDB with explicit column alignment and
        type-safe coercion (NaN floats must not land in VARCHAR columns)."""
        try:
            df = self.master_df.copy()
            for col in self.RECORD_COLUMNS:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[self.RECORD_COLUMNS]
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            for c in ['quantity', 'price', 'cost_basis', 'cost_per_share', 'gain_loss',
                      'gain_loss_pct', 'market_value', 'weight_pct']:
                df[c] = pd.to_numeric(df[c], errors='coerce')
            for c in ['symbol', 'description', 'asset_type', 'source_file', 'month',
                      'quarter', 'account', 'action']:
                df[c] = df[c].astype(object).where(df[c].notna(), None)
            df['year'] = pd.to_numeric(df['year'], errors='coerce').astype('Int64')
            self.conn.execute("DELETE FROM records")
            self.conn.register("temp_records_df", df)
            self.conn.execute("INSERT INTO records SELECT * FROM temp_records_df")
            self.conn.unregister("temp_records_df")
        except Exception:
            pass

    SUPPORTED_EXTENSIONS = ('.csv', '.tsv', '.txt', '.xlsx', '.xls', '.json', '.parquet', '.pqt', '.feather', '.orc', '.html', '.xml', '.htm')

    def _read_file_to_df(self, path, filename):
        ext = os.path.splitext(filename)[1].lower()
        try:
            if ext == '.csv':
                # Auto-detect delimiter (commas, semicolons, tabs, pipes)
                try:
                    import csv as _csv
                    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
                        sample = f.read(8192)
                    dialect = _csv.Sniffer().sniff(sample, delimiters=',;\t|')
                    sep = dialect.delimiter
                except Exception:
                    sep = ','
                return pd.read_csv(path, sep=sep, on_bad_lines='skip', encoding='utf-8-sig')
            elif ext in ('.tsv', '.txt'):
                return pd.read_csv(path, sep='\t', on_bad_lines='skip', encoding='utf-8-sig')
            elif ext in ('.xlsx', '.xls'):
                # Read all sheets and concatenate (broker exports often use multiple sheets)
                xls = pd.read_excel(path, sheet_name=None)
                if not xls:
                    return pd.DataFrame()
                # Find the sheet with the most data (by column count)
                best = max(xls.values(), key=lambda df: len(df.columns) if df is not None else 0)
                return best if best is not None else pd.DataFrame()
            elif ext == '.json':
                # Handle both record-array and nested JSON
                try:
                    df = pd.read_json(path)
                    # Detect nested structure: single column with dict/list values
                    if df.shape[1] == 1 and df.iloc[:, 0].apply(lambda x: isinstance(x, (dict, list))).any():
                        import json as _json
                        with open(path, 'r', encoding='utf-8-sig') as f:
                            raw = _json.load(f)
                        if isinstance(raw, dict):
                            for key in ['data', 'records', 'positions', 'holdings', 'trades', 'items']:
                                if key in raw and isinstance(raw[key], list):
                                    return pd.json_normalize(raw[key])
                        return pd.DataFrame()
                    return df
                except ValueError:
                    # Try normalizing nested JSON (common in API exports)
                    import json as _json
                    with open(path, 'r', encoding='utf-8-sig') as f:
                        data = _json.load(f)
                    if isinstance(data, list):
                        return pd.json_normalize(data)
                    elif isinstance(data, dict):
                        # Try common nested structures
                        for key in ['data', 'records', 'positions', 'holdings', 'trades', 'items']:
                            if key in data and isinstance(data[key], list):
                                return pd.json_normalize(data[key])
                        return pd.json_normalize(data)
                    return pd.DataFrame()
            elif ext in ('.parquet', '.pqt'):
                return pd.read_parquet(path)
            elif ext == '.feather':
                return pd.read_feather(path)
            elif ext == '.orc':
                return pd.read_orc(path)
            elif ext in ('.html', '.htm'):
                tables = pd.read_html(path)
                # Find the table with the most rows (broker exports may have header tables)
                if tables:
                    best = max(tables, key=lambda t: len(t))
                    return best
                return pd.DataFrame()
            elif ext == '.xml':
                # XML is common for broker exports (e.g. OFX-derived, SOAP APIs)
                try:
                    return pd.read_xml(path)
                except Exception:
                    # Fallback: parse XML manually for position/trade structures
                    import xml.etree.ElementTree as ET
                    tree = ET.parse(path)
                    root = tree.getroot()
                    rows = []
                    # Look for repeating child elements (positions, trades, etc.)
                    for parent in root.iter():
                        children = list(parent)
                        if children and all(child.tag == children[0].tag for child in children) and len(children) > 1:
                            for child in children:
                                row = {}
                                for elem in child:
                                    row[elem.tag.lower()] = elem.text
                                if row:
                                    rows.append(row)
                            if rows:
                                return pd.DataFrame(rows)
                    return pd.DataFrame()
        except Exception:
            return pd.DataFrame()
        return pd.DataFrame()

    def import_multi(self, paths_str):
        """Import from multiple paths (comma or semicolon separated). Each can be a folder or single file."""
        paths = [p.strip() for p in paths_str.replace(';', ',').split(',') if p.strip()]
        total = 0
        for p in paths:
            if os.path.isfile(p):
                total += self._import_single_file(p)
            elif os.path.isdir(p):
                total += self.import_folder(p)
        return total

    def _import_single_file(self, file_path):
        """Import a single file directly."""
        fname = os.path.basename(file_path)
        ext = os.path.splitext(fname)[1].lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            return 0
        try:
            df = self._read_file_to_df(file_path, fname)
            if df.empty:
                return 0
            self.raw_files[fname] = df.copy()
            df.columns = [c.strip().lower().replace(' ', '_').replace('.', '') for c in df.columns]
            date_col = next((c for c in df.columns if any(x in c for x in ['date','run','trade','time','timestamp'])), None)
            if date_col:
                df['date'] = pd.to_datetime(df[date_col], errors='coerce')
                if df['date'].isna().all():
                    # Column exists but nothing parsed — fall back to filename
                    df['date'] = _infer_date_from_filename(fname, file_path)
            else:
                # Positions exports (e.g. Fidelity) carry the as-of date only in
                # the filename. Infer it so bookkeeping snapshots import at all.
                df['date'] = _infer_date_from_filename(fname, file_path)
            col_map = {
                'ticker':'symbol', 'stock':'symbol', 'asset':'symbol',
                'name':'symbol', 'security':'symbol', 'description':'description',
                'qty':'quantity', 'shares':'quantity', 'units':'quantity',
                'trade_price':'price', 'cost':'price', 'close':'price',
                'adj_close':'price', 'last_price':'price', 'current_value':'market_value',
                'cost_basis_total':'cost_basis', 'cost_basis_per_share':'cost_per_share',
                'average_cost_basis':'cost_per_share',
                'gain/loss_dollar':'gain_loss', 'gain/loss_percent':'gain_loss_pct',
                'unrealized_gain/loss':'gain_loss', 'percent_of_account':'weight_pct',
                'type':'asset_type', 'account_name':'account', 'account_number':'account',
            }
            for old, new in col_map.items():
                if old in df.columns and new not in df.columns:
                    df[new] = df[old]
            if 'symbol' in df.columns:
                df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()
                df['symbol'] = df['symbol'].apply(lambda x: f"{x}-USD" if x in ['BTC','ETH','SOL','XRP','ADA','DOT','DOGE','AVAX','MATIC','LINK'] else x)
            df = df.dropna(subset=['date', 'symbol'])
            if df.empty:
                return 0
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.strftime('%B')
            df['quarter'] = 'Q' + df['date'].dt.quarter.astype(str)
            df['source_file'] = fname
            for col in ['quantity','price','amount','action','account','cost_basis','cost_per_share','gain_loss','gain_loss_pct','market_value','weight_pct','description','asset_type']:
                if col not in df.columns:
                    df[col] = np.nan
            keep = ['date','symbol','quantity','price','cost_basis','cost_per_share','gain_loss','gain_loss_pct','market_value','weight_pct','description','asset_type','source_file','year','month','quarter','account','action']
            new_df = df[[c for c in keep if c in df.columns]]
            if self.master_df.empty:
                self.master_df = new_df.sort_values('date').drop_duplicates()
            else:
                self.master_df = pd.concat([self.master_df, new_df], ignore_index=True).sort_values('date').drop_duplicates()
            self._update_import_summary(fname, new_df)
            self._persist_records()
            self._compute_holdings_and_prices()
            self._generate_returns_series()
            return len(new_df)
        except Exception:
            return 0

    def _update_import_summary(self, filename, df):
        """Track import summary per file: symbols, record count, date range, file type."""
        if not hasattr(self, 'import_summary'):
            self.import_summary = []
        syms = df['symbol'].unique().tolist() if 'symbol' in df.columns else []
        ext = os.path.splitext(filename)[1].lower()
        date_min = df['date'].min() if 'date' in df.columns and not df['date'].isna().all() else None
        date_max = df['date'].max() if 'date' in df.columns and not df['date'].isna().all() else None
        self.import_summary.append({
            'file': filename,
            'format': ext,
            'records': len(df),
            'symbols': syms,
            'date_from': str(date_min.date()) if date_min and pd.notna(date_min) else 'N/A',
            'date_to': str(date_max.date()) if date_max and pd.notna(date_max) else 'N/A',
        })

    def get_import_summary(self):
        return getattr(self, 'import_summary', [])

    def get_asset_source_map(self):
        """Return mapping of symbol -> list of source files it came from."""
        if self.master_df.empty or 'symbol' not in self.master_df.columns or 'source_file' not in self.master_df.columns:
            return {}
        return self.master_df.groupby('symbol')['source_file'].apply(lambda x: sorted(x.unique().tolist())).to_dict()

    def add_manual_record(self, date, symbol, quantity, price, cost_basis=None,
                          cost_per_share=None, market_value=None, gain_loss=None,
                          gain_loss_pct=None, description='', asset_type='',
                          account='', action='', source='manual'):
        """Add a single record entered manually by the user.

        Validates and coerces all fields, derives missing values where the
        bookkeeping rules allow (e.g. market_value = qty × price), and triggers
        a full recompute + math audit so the books stay reconciled.
        Returns (ok: bool, message: str).
        """
        try:
            # Parse date
            if isinstance(date, str):
                date = pd.to_datetime(date, errors='coerce')
            elif hasattr(date, 'date'):  # datetime
                date = pd.to_datetime(date)
            if pd.isna(date):
                return False, "Invalid or missing date."

            # Parse symbol
            sym = str(symbol or '').strip().upper()
            if not sym or sym in self.JUNK_SYMBOLS:
                return False, "Invalid or missing symbol."
            # Crypto normalization
            if sym in ['BTC','ETH','SOL','XRP','ADA','DOT','DOGE','AVAX','MATIC','LINK']:
                sym = f"{sym}-USD"

            # Parse numerics
            def _num(v):
                if v is None or v == '':
                    return np.nan
                try:
                    return float(str(v).replace('$','').replace(',','').replace('%','').strip())
                except Exception:
                    return np.nan

            qty = _num(quantity)
            prc = _num(price)
            cb = _num(cost_basis)
            cps = _num(cost_per_share)
            mv = _num(market_value)
            gl = _num(gain_loss)
            glp = _num(gain_loss_pct)

            if pd.isna(qty) or qty == 0:
                return False, "Quantity is required and must be non-zero."

            # Derive market_value if missing (bookkeeping: MV = qty × price)
            if pd.isna(mv) and not pd.isna(prc):
                mv = qty * prc
            # Derive price if missing but MV is known
            if pd.isna(prc) and not pd.isna(mv) and abs(qty) > 1e-9:
                prc = mv / qty

            # Derive cost basis via the same precedence as imports
            derived_cb = self._derive_row_cost_basis(qty, cb, cps, mv, gl, glp)
            basis_known = derived_cb is not None

            # Derive gain/loss if basis is known
            if basis_known and pd.isna(gl) and not pd.isna(mv):
                gl = mv - derived_cb
            # Derive gain/loss % if basis is known
            if basis_known and pd.isna(glp) and derived_cb > 1e-9 and not pd.isna(gl):
                glp = gl / derived_cb * 100

            # Build the record row
            row = {
                'date': date,
                'symbol': sym,
                'quantity': qty,
                'price': prc,
                'cost_basis': cb if not pd.isna(cb) else (cps * abs(qty) if not pd.isna(cps) else np.nan),
                'cost_per_share': cps,
                'gain_loss': gl,
                'gain_loss_pct': glp,
                'market_value': mv,
                'weight_pct': np.nan,
                'description': description or '',
                'asset_type': asset_type or '',
                'source_file': source,
                'year': date.year,
                'month': date.strftime('%B'),
                'quarter': 'Q' + str(date.quarter),
                'account': account or '',
                'action': action or '',
            }
            new_row = pd.DataFrame([row])
            if self.master_df.empty:
                self.master_df = new_row
            else:
                self.master_df = pd.concat([self.master_df, new_row], ignore_index=True).sort_values('date').drop_duplicates()
            self._update_import_summary(source, new_row)
            self._persist_records()
            self._data_version += 1  # invalidate caches
            self._memo_cache = {}
            self._chart_cache = {}
            self._compute_holdings_and_prices()
            self._generate_returns_series()
            self.run_math_audit()
            return True, f"Saved: {sym} {qty} @ ${prc:.2f}" if not pd.isna(prc) else f"Saved: {sym} {qty}"
        except Exception as ex:
            return False, f"Error: {ex}"

    def delete_records_by_source(self, source):
        """Delete all records matching a source_file (e.g. 'manual' or a filename)."""
        if self.master_df.empty or 'source_file' not in self.master_df.columns:
            return 0
        before = len(self.master_df)
        self.master_df = self.master_df[self.master_df['source_file'] != source].reset_index(drop=True)
        deleted = before - len(self.master_df)
        if deleted > 0:
            self._persist_records()
            self._data_version += 1
            self._memo_cache = {}
            self._chart_cache = {}
            self._compute_holdings_and_prices()
            self._generate_returns_series()
            self.run_math_audit()
        return deleted

    def clear_all_data(self):
        """Wipe all imported/manual data and reset the engine to empty state."""
        self.master_df = pd.DataFrame()
        self.holdings = pd.DataFrame()
        self.prices = pd.DataFrame()
        self.returns_series = pd.Series(dtype=float)
        self.equity_series = pd.Series(dtype=float)
        self.total_value = 0.0
        self.total_cost_basis = 0.0
        self.import_summary = []
        self.math_audit = []
        self.raw_files = {}
        try:
            self.conn.execute("DELETE FROM records")
        except Exception:
            pass
        self._data_version += 1
        self._memo_cache = {}
        self._chart_cache = {}

    def import_folder(self, folder_path):
        dfs = []
        if not hasattr(self, 'raw_files'):
            self.raw_files = {}
        for root, _, files in os.walk(folder_path):
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                if ext in self.SUPPORTED_EXTENSIONS:
                    path = os.path.join(root, f)
                    try:
                        df = self._read_file_to_df(path, f)
                        if df.empty:
                            continue
                        self.raw_files[f] = df.copy()
                        df.columns = [c.strip().lower().replace(' ', '_').replace('.', '') for c in df.columns]
                        date_col = next((c for c in df.columns if any(x in c for x in ['date','run','trade','time','timestamp'])), None)
                        if date_col:
                            df['date'] = pd.to_datetime(df[date_col], errors='coerce')
                            if df['date'].isna().all():
                                df['date'] = _infer_date_from_filename(f, path)
                        else:
                            # Positions exports carry the as-of date in the filename
                            df['date'] = _infer_date_from_filename(f, path)
                        col_map = {
                            'ticker':'symbol', 'stock':'symbol', 'asset':'symbol',
                            'name':'symbol', 'security':'symbol', 'description':'description',
                            'qty':'quantity', 'shares':'quantity', 'units':'quantity',
                            'trade_price':'price', 'cost':'price', 'close':'price',
                            'adj_close':'price', 'last_price':'price', 'current_value':'market_value',
                            'cost_basis_total':'cost_basis', 'cost_basis_per_share':'cost_per_share',
                            'average_cost_basis':'cost_per_share',
                            'gain/loss_dollar':'gain_loss', 'gain/loss_percent':'gain_loss_pct',
                            'unrealized_gain/loss':'gain_loss', 'percent_of_account':'weight_pct',
                            'type':'asset_type', 'account_name':'account', 'account_number':'account',
                        }
                        for old, new in col_map.items():
                            if old in df.columns and new not in df.columns:
                                df[new] = df[old]
                        if 'symbol' in df.columns:
                            df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()
                            df['symbol'] = df['symbol'].apply(lambda x: f"{x}-USD" if x in ['BTC','ETH','SOL','XRP','ADA','DOT','DOGE','AVAX','MATIC','LINK'] else x)
                        df = df.dropna(subset=['date', 'symbol'])
                        if df.empty:
                            continue
                        df['year'] = df['date'].dt.year
                        df['month'] = df['date'].dt.strftime('%B')
                        df['quarter'] = 'Q' + df['date'].dt.quarter.astype(str)
                        df['source_file'] = f
                        for col in ['quantity','price','amount','action','account','cost_basis','cost_per_share','gain_loss','gain_loss_pct','market_value','weight_pct','description','asset_type']:
                            if col not in df.columns:
                                df[col] = np.nan
                        keep = ['date','symbol','quantity','price','cost_basis','cost_per_share','gain_loss','gain_loss_pct','market_value','weight_pct','description','asset_type','source_file','year','month','quarter','account','action']
                        filtered = df[[c for c in keep if c in df.columns]]
                        dfs.append(filtered)
                        self._update_import_summary(f, filtered)
                    except Exception:
                        continue
        if dfs:
            self.master_df = pd.concat(dfs, ignore_index=True).sort_values('date').drop_duplicates()
            self._persist_records()
            self._compute_holdings_and_prices()
            self._generate_returns_series()
            return len(self.master_df)
        return 0

    JUNK_SYMBOLS = {'PORTFOLIO', 'TOTAL', 'CASH', 'SUMMARY', 'NAN', '', 'NONE', 'ACCOUNT TOTAL', 'GRAND TOTAL'}

    @staticmethod
    def _clean_numeric(s):
        """Convert formatted numeric columns ('$1,234.56', '(500)', '12.5%') to floats.
        Handles object dtype and pandas>=3's dedicated str dtype."""
        try:
            if s.dtype == object or pd.api.types.is_string_dtype(s):
                t = s.astype(str).str.strip()
                neg = t.str.startswith('(') & t.str.endswith(')')
                t = t.str.replace(r'[\$,%\s]', '', regex=True).str.replace(r'[()]', '', regex=True)
                t = pd.to_numeric(t, errors='coerce')
                return t.where(~neg, -t)
            return pd.to_numeric(s, errors='coerce')
        except Exception:
            return pd.to_numeric(s, errors='coerce')

    @staticmethod
    def _derive_row_cost_basis(qty, cb, cps, mv, gl, gl_pct):
        """Derive a row-level cost basis from the record's own fields only.

        Precedence: explicit total basis → per-share basis × qty →
        MV − G/L → MV / (1 + G/L%). Never fabricates a basis from price
        history: if the record carries no basis information, returns None
        so gains/losses stay honestly unknown instead of invented.
        """
        if cb is not None and cb > 1e-9:
            return cb
        if cps is not None and cps > 1e-9 and qty is not None and abs(qty) > 1e-9:
            return cps * abs(qty)
        if mv is not None and gl is not None:
            v = mv - gl
            if v > 1e-9:
                return v
        if mv is not None and gl_pct is not None and gl_pct > -100.0:
            v = mv / (1.0 + gl_pct / 100.0)
            if v > 1e-9:
                return v
        return None

    def _compute_holdings_and_prices(self):
        """Recompute holdings, prices, market values, G/L and totals (bookkeeping rules).

        MATH RULES (the previous version violated all of these):
          1. A symbol's current quantity comes from its LATEST dated record
             (position snapshot), NOT the sum over all imported rows —
             summing snapshots multiplies share counts and broke every
             downstream figure. When only buy/sell trade rows exist, the
             position is the signed cumulative sum of those trades.
          2. Cost basis is only what the records state (total basis,
             per-share basis, or MV − G/L). It is never estimated from
             historical prices.
          3. market_value = quantity × latest close; falls back to the
             snapshot's own stated market value when live prices are
             unavailable (money-market funds), so cash-like positions no
             longer silently vanish from the total.
          4. gain_loss = market_value − cost_basis, and only when the cost
             basis is actually known. gain_loss_pct = gain_loss / cost_basis.
        """
        self._audit_notes = []
        self.holdings = pd.DataFrame()
        self.prices = pd.DataFrame()
        self.equity_series = pd.Series(dtype=float)
        self.returns_series = pd.Series(dtype=float)
        self.total_value = 0.0
        self.total_cost_basis = 0.0
        self.total_gain_loss = 0.0
        self._snap_rows = pd.DataFrame()
        self._trade_rows = pd.DataFrame()
        if self.master_df.empty:
            return
        df = self.master_df.copy()
        for col in ['quantity', 'price', 'cost_basis', 'cost_per_share', 'gain_loss',
                    'gain_loss_pct', 'market_value', 'weight_pct']:
            if col in df.columns:
                df[col] = self._clean_numeric(df[col])
            else:
                df[col] = np.nan
        df = df[df['symbol'].notna()]
        df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()
        df = df[~df['symbol'].isin(self.JUNK_SYMBOLS)]
        df = df[df['symbol'].apply(lambda s: bool(s) and len(s) <= 12)]
        df = df.dropna(subset=['date'])
        if df.empty:
            return

        # ---- classify rows: trade (buy/sell) vs position snapshot ----
        action = df['action'].fillna('').astype(str).str.lower() if 'action' in df.columns else pd.Series('', index=df.index)
        is_buy = action.apply(lambda a: any(k in a for k in _BUY_ACTIONS))
        is_sell = action.apply(lambda a: any(k in a for k in _SELL_ACTIONS))
        has_qty = df['quantity'].notna()
        df['_row_type'] = np.where((is_buy | is_sell) & has_qty, 'trade', 'snapshot')
        # signed quantity: buys positive, sells negative
        df['_signed_qty'] = np.where(is_sell, -df['quantity'], df['quantity'])

        # ---- row-level cost basis (derived BEFORE any aggregation) ----
        df['_row_cb'] = [
            np.nan if cb is None else cb
            for cb in (
                self._derive_row_cost_basis(q, cb_, cps, mv, gl, glp)
                for q, cb_, cps, mv, gl, glp in zip(df['quantity'], df['cost_basis'],
                                                     df['cost_per_share'], df['market_value'],
                                                     df['gain_loss'], df['gain_loss_pct']))
        ]

        # ---- aggregate to one row per (symbol, date) ----
        # Snapshot rows: same-day lots/accounts sum (quantity, basis, stated value).
        snap = df[df['_row_type'] == 'snapshot'].groupby(['symbol', 'date'], as_index=False).agg(
            quantity=('quantity', 'sum'), cost_basis=('_row_cb', 'sum'),
            stated_mv=('market_value', 'sum'), price=('price', 'last'))
        # Trade rows: net signed shares traded that day + cash cost of buys.
        trades = df[df['_row_type'] == 'trade'].groupby(['symbol', 'date'], as_index=False).agg(
            signed_qty=('_signed_qty', 'sum'), buy_cost=('_row_cb', 'sum'))
        self._snap_rows, self._trade_rows = snap, trades

        snap_syms = set(snap['symbol']) if not snap.empty else set()
        trade_syms = set(trades['symbol']) if not trades.empty else set()
        trade_only = trade_syms - snap_syms  # snapshots are ground truth when both exist

        # ---- fetch live prices for every candidate symbol (parallel) ----
        # Sequential fetches were the single biggest import bottleneck: each
        # yfinance call blocks ~1-3s, and a 30-symbol portfolio took over a
        # minute. ThreadPoolExecutor (max 8 workers) cuts that to ~1/8.
        candidate_syms = sorted(snap_syms | trade_only)
        fetchable = [s for s in candidate_syms if s not in MONEY_MARKET_FUNDS]

        def _fetch_one(sym):
            try:
                sym_data = fetch_daily_data(sym, period='5y')
                if sym_data is not None and not sym_data.empty and 'Close' in sym_data.columns:
                    closes = sym_data['Close'].dropna()
                    if not closes.empty:
                        return sym, closes
            except Exception:
                pass
            return sym, None

        price_frames = {}
        if fetchable:
            with ThreadPoolExecutor(max_workers=min(8, len(fetchable))) as ex:
                for sym, closes in ex.map(_fetch_one, fetchable):
                    if closes is not None:
                        price_frames[sym] = closes
        self.prices = pd.DataFrame(price_frames) if price_frames else pd.DataFrame()

        # ---- build the current holdings table ----
        rows = []
        for sym in candidate_syms:
            if sym in snap_syms:
                g = snap[snap['symbol'] == sym].sort_values('date')
                latest = g.iloc[-1]
                qty = _safe_optional_float(latest['quantity'])
                cb = _safe_optional_float(latest['cost_basis'])
                stated_mv = _safe_optional_float(latest['stated_mv'])
                pos_type = 'snapshot'
                pos_date = latest['date']
            else:
                g = trades[trades['symbol'] == sym].sort_values('date')
                qty = _safe_optional_float(g['signed_qty'].sum())
                buys = g[g['signed_qty'] > 0]
                buy_qty = float(buys['signed_qty'].sum()) if not buys.empty else 0.0
                buy_cost = float(buys['buy_cost'].sum()) if not buys.empty else 0.0
                # Average-cost method (only method possible without lot data)
                cb = (buy_cost / buy_qty * qty) if (buy_qty > 1e-9 and qty is not None) else None
                if cb is not None and cb <= 1e-9:
                    cb = None
                stated_mv = None
                pos_type = 'trades (avg cost)'
                pos_date = g.iloc[-1]['date']
            if qty is None or abs(qty) <= 1e-9:
                if stated_mv is None or stated_mv <= 1e-9:
                    continue  # nothing held and nothing stated
            rows.append({'symbol': sym, 'quantity': qty if qty is not None else 0.0,
                         'cost_basis': cb, 'stated_mv': stated_mv,
                         'pos_type': pos_type, 'pos_date': pos_date})
        if not rows:
            return
        holdings = pd.DataFrame(rows)
        # Pre-create result columns so .at never enlarges and dtypes stay numeric
        for col in ['price', 'market_value', 'gain_loss', 'gain_loss_pct', 'cost_per_share']:
            holdings[col] = np.nan
        holdings['mv_source'] = 'none'
        holdings['basis_known'] = False

        # ---- value every holding ----
        last_closes = {c: float(self.prices[c].dropna().iloc[-1])
                      for c in (self.prices.columns if self.prices.ndim == 2 else [])}
        for idx, row in holdings.iterrows():
            sym = row['symbol']
            qty = _safe_float(row['quantity'], 0.0)
            stated_mv = _safe_optional_float(row['stated_mv'])
            cb = _safe_optional_float(row['cost_basis'])
            mv = None
            price = None
            source = 'none'
            if sym in last_closes and abs(qty) > 1e-9:
                price = last_closes[sym]
                mv = qty * price
                source = 'live'
            elif stated_mv is not None and stated_mv > 1e-9:
                mv = stated_mv
                price = (mv / qty) if abs(qty) > 1e-9 else np.nan
                source = 'snapshot'
                self._audit_notes.append(f"{sym}: valued from snapshot market value (no live price)")
            if mv is None:
                self._audit_notes.append(f"{sym}: no live price and no stated value — excluded from totals")
            holdings.at[idx, 'price'] = price if price is not None else np.nan
            holdings.at[idx, 'market_value'] = mv if mv is not None else np.nan
            holdings.at[idx, 'mv_source'] = source
            if mv is not None and cb is not None and cb > 1e-9:
                holdings.at[idx, 'gain_loss'] = mv - cb
                holdings.at[idx, 'gain_loss_pct'] = (mv - cb) / cb * 100.0
                holdings.at[idx, 'basis_known'] = True
            else:
                if mv is not None:
                    self._audit_notes.append(f"{sym}: cost basis unknown in records — G/L left unknown (not estimated)")
            holdings.at[idx, 'cost_per_share'] = (cb / abs(qty)) if (cb is not None and cb > 1e-9 and abs(qty) > 1e-9) else np.nan
        holdings['quantity'] = holdings['quantity'].astype(float)

        # ---- totals (only what is actually known) ----
        valued = holdings[holdings['market_value'].notna()]
        self.total_value = float(valued['market_value'].sum()) if not valued.empty else 0.0
        with_basis = holdings[holdings['basis_known'] == True]  # noqa: E712
        self.total_cost_basis = float(with_basis['cost_basis'].sum()) if not with_basis.empty else 0.0
        self.total_gain_loss = float(with_basis['gain_loss'].sum()) if not with_basis.empty else 0.0
        if self.total_value > 1e-9:
            holdings['weight_pct'] = holdings['market_value'] / self.total_value * 100.0
        else:
            holdings['weight_pct'] = np.nan
        if self._open_position_symbols:
            missing_from_books = self._open_position_symbols - set(holdings['symbol'])
            extra_in_books = set(holdings['symbol']) - self._open_position_symbols
            if missing_from_books:
                self._audit_notes.append(f"myTickers lists {len(missing_from_books)} symbols with no current holding: {', '.join(sorted(missing_from_books)[:8])}")
            if extra_in_books:
                self._audit_notes.append(f"{len(extra_in_books)} held symbols are not in myTickers.tsv (bookkeeping uses the snapshot, not the ticker list)")
        self.holdings = holdings.reset_index(drop=True)
        # Holdings/returns changed: invalidate all cached stats & charts.
        self._data_version += 1
        self._stats_cache.clear()
        self._chart_cache.clear()

    def _memo(self, key, fn):
        """Version-stamped memoization. Cached results are reused until the
        underlying data changes (_data_version bumps on every import), so
        repeated tab navigations and audit checks don't recompute anything."""
        v = self._data_version
        entry = self._stats_cache.get(key)
        if entry is not None and entry[0] == v:
            return entry[1]
        result = fn()
        self._stats_cache[key] = (v, result)
        return result

    def _chart_memo(self, key, fn):
        """Version-stamped memoization for base64 chart images."""
        v = self._data_version
        entry = self._chart_cache.get(key)
        if entry is not None and entry[0] == v:
            return entry[1]
        result = fn()
        self._chart_cache[key] = (v, result)
        return result

    def _build_equity_series(self):
        """Portfolio value time series from the books: V(t) = Σ qty_i(t) × price_i(t).

        qty_i(t) is each symbol's recorded position as of date t — the latest
        snapshot on or before t (snapshots are step functions) or the signed
        cumulative sum of trades for trade-only symbols. Only symbols with
        live price history enter the curve; coverage is reported to the audit.
        """
        if self.prices.empty or self.prices.ndim != 2:
            return pd.Series(dtype=float)
        price_index = self.prices.index
        pos_frames = {}
        if not self._snap_rows.empty:
            for sym, g in self._snap_rows.groupby('symbol'):
                s = g.sort_values('date').drop_duplicates('date', keep='last').set_index('date')['quantity']
                pos_frames[sym] = s
        if not self._trade_rows.empty:
            snap_syms = set(self._snap_rows['symbol']) if not self._snap_rows.empty else set()
            for sym, g in self._trade_rows.groupby('symbol'):
                if sym in snap_syms:
                    continue  # snapshot rows dominate when both exist
                s = g.sort_values('date').groupby('date')['signed_qty'].sum().cumsum()
                pos_frames[sym] = s
        if not pos_frames:
            return pd.Series(dtype=float)
        pos = pd.DataFrame({sym: pd.Series(s) for sym, s in pos_frames.items()})
        full_idx = pos.index.union(price_index)
        pos = pos.reindex(full_idx).ffill()
        pos = pos[[c for c in pos.columns if c in self.prices.columns]]
        if pos.empty:
            return pd.Series(dtype=float)
        pos = pos.fillna(0.0)
        pos = pos.loc[price_index]
        px = self.prices
        values = (pos * px).sum(axis=1, skipna=True)
        active = pos.sum(axis=1) != 0
        values = values[active]
        values = values[values != 0]
        if values.empty:
            return pd.Series(dtype=float)
        return values.astype(float)

    def _generate_returns_series(self):
        """Portfolio daily returns.

        Primary: pct_change of the bookkeeping equity series (actual recorded
        positions × actual prices). Fallbacks, in order: current-value-weighted
        average of per-symbol returns; equal-weight average of per-symbol
        RETURNS (never the average of raw price levels, which mixes scales).
        """
        self.equity_series = self._build_equity_series()
        if not self.equity_series.empty and len(self.equity_series) >= 2:
            r = self.equity_series.pct_change()
            r = r.replace([np.inf, -np.inf], np.nan).dropna()
            if not r.empty:
                self.returns_series = r
                self.run_math_audit()
                return
        if not self.prices.empty and self.prices.ndim == 2 and not self.holdings.empty:
            weighted = pd.Series(0.0, index=self.prices.index)
            total_mv = 0.0
            sym_mv = {}
            for _, row in self.holdings.iterrows():
                sym = row['symbol']
                qty = _safe_float(row.get('quantity'), 0.0)
                if sym in self.prices.columns and abs(qty) > 1e-9:
                    col = self.prices[sym].dropna()
                    if not col.empty:
                        mv = qty * float(col.iloc[-1])
                        sym_mv[sym] = mv
                        total_mv += mv
            if total_mv > 0:
                for sym, mv in sym_mv.items():
                    w = mv / total_mv
                    weighted = weighted + self.prices[sym].pct_change().fillna(0) * w
                r = weighted.dropna()
                if not r.empty:
                    self.returns_series = r
                    self.run_math_audit()
                    return
            valid_cols = [c for c in self.prices.columns if c not in self.JUNK_SYMBOLS]
            if valid_cols:
                # Average of per-symbol RETURNS (not of price levels)
                r = self.prices[valid_cols].pct_change().mean(axis=1).dropna()
                if not r.empty:
                    self.returns_series = r
        self.run_math_audit()

    # ====================== MATH AUDIT (multi-review verification) ======================
    @staticmethod
    def _dec(x):
        """Exact decimal conversion of a finite float (round-trip safe)."""
        return Decimal(repr(float(x)))

    def run_math_audit(self):
        """Multi-review verification of every headline figure.

        Each check re-derives a number through an INDEPENDENT arithmetic path
        (exact Decimal arithmetic over the raw records, or a different
        algorithm) and requires it to reconcile with the engine's pandas/float
        path. Runs automatically after every data update; results are shown
        in the Math Audit tab. A FAIL means the books do not add up.
        """
        checks = []

        def add(name, status, detail):
            # Callers pass bools (computed verdicts) or status strings
            if status is True:
                status = 'PASS'
            elif status is False:
                status = 'FAIL'
            checks.append({'name': name, 'status': status, 'detail': detail})

        def close(a, b, rel_tol=1e-9, abs_tol=1e-6):
            try:
                a, b = float(a), float(b)
            except (TypeError, ValueError):
                return False
            return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))

        h = self.holdings
        have_holdings = (not h.empty) and 'market_value' in h.columns
        have_returns = not self.returns_series.empty

        # ---- 1. Total value = Σ market values (Decimal re-summation) ----
        try:
            if have_holdings:
                mv_sum = sum((self._dec(v) for v in h['market_value'].dropna()), Decimal(0))
                add("Total value = Σ market values",
                    close(float(mv_sum), self.total_value, 1e-9, 0.005),
                    f"Decimal sum {float(mv_sum):,.6f} vs engine total {self.total_value:,.6f}")
            else:
                add("Total value = Σ market values", 'SKIP', "No holdings loaded")
        except Exception as ex:
            add("Total value = Σ market values", 'FAIL', f"check error: {ex}")

        # ---- 2. Market value = quantity × price (every live holding) ----
        try:
            if have_holdings:
                worst, worst_diff = None, 0.0
                n_checked = 0
                for _, row in h[h['mv_source'] == 'live'].iterrows():
                    q, p, mv = row['quantity'], row['price'], row['market_value']
                    if pd.notna(q) and pd.notna(p) and pd.notna(mv):
                        n_checked += 1
                        d = abs(float(q) * float(p) - float(mv))
                        if d > worst_diff:
                            worst, worst_diff = row['symbol'], d
                if n_checked:
                    add("MV = quantity × price (live holdings)",
                        worst_diff <= 1e-6,
                        f"{n_checked} holdings checked; largest deviation ${worst_diff:.8f}"
                        + (f" ({worst})" if worst else ""))
                else:
                    add("MV = quantity × price (live holdings)", 'SKIP', "No live-priced holdings")
            else:
                add("MV = quantity × price (live holdings)", 'SKIP', "No holdings loaded")
        except Exception as ex:
            add("MV = quantity × price (live holdings)", 'FAIL', f"check error: {ex}")

        # ---- 3. Weights sum to 100% ----
        try:
            if have_holdings and self.total_value > 0:
                w = h['weight_pct'].dropna()
                if len(w):
                    w_sum = sum((self._dec(v) for v in w), Decimal(0))
                    add("Weights sum to 100%", close(float(w_sum), 100.0, 1e-9, 0.05),
                        f"Σ weights = {float(w_sum):.6f}%")
                else:
                    add("Weights sum to 100%", 'SKIP', "No weighted holdings")
            else:
                add("Weights sum to 100%", 'SKIP', "No valued holdings")
        except Exception as ex:
            add("Weights sum to 100%", 'FAIL', f"check error: {ex}")

        # ---- 4. Weight = MV / total × 100 (per holding) ----
        try:
            if have_holdings and self.total_value > 0:
                bad = []
                for _, row in h.iterrows():
                    mv, wt = row['market_value'], row['weight_pct']
                    if pd.notna(mv) and pd.notna(wt):
                        if not close(float(wt), float(mv) / self.total_value * 100.0, 1e-9, 1e-6):
                            bad.append(row['symbol'])
                add("Weight = MV / total (each holding)", (not bad),
                    "all holdings consistent" if not bad else f"mismatch: {', '.join(bad[:5])}")
            else:
                add("Weight = MV / total (each holding)", 'SKIP', "No valued holdings")
        except Exception as ex:
            add("Weight = MV / total (each holding)", 'FAIL', f"check error: {ex}")

        # ---- 5/6. G/L and G/L% identities (known-basis holdings) ----
        try:
            if have_holdings:
                kb = h[h['basis_known'] == True]  # noqa: E712
                if not kb.empty:
                    worst_gl, worst_pct = 0.0, 0.0
                    for _, row in kb.iterrows():
                        mv, cb, gl, glp = (row['market_value'], row['cost_basis'],
                                           row['gain_loss'], row['gain_loss_pct'])
                        worst_gl = max(worst_gl, abs(float(mv) - float(cb) - float(gl)))
                        worst_pct = max(worst_pct, abs((float(mv) - float(cb)) / float(cb) * 100.0 - float(glp)))
                    add("G/L = MV − cost basis", worst_gl <= 0.005,
                        f"{len(kb)} holdings; largest deviation ${worst_gl:.8f}")
                    add("G/L% = (MV − CB) / CB × 100", worst_pct <= 0.005,
                        f"largest deviation {worst_pct:.8f}%")
                else:
                    add("G/L = MV − cost basis", 'SKIP', "No holdings with known cost basis")
                    add("G/L% = (MV − CB) / CB × 100", 'SKIP', "No holdings with known cost basis")
            else:
                add("G/L = MV − cost basis", 'SKIP', "No holdings loaded")
                add("G/L% = (MV − CB) / CB × 100", 'SKIP', "No holdings loaded")
        except Exception as ex:
            add("G/L = MV − cost basis", 'FAIL', f"check error: {ex}")
            add("G/L% = (MV − CB) / CB × 100", 'FAIL', f"check error: {ex}")

        # ---- 7. Portfolio identity: Σ G/L = Σ MV − Σ CB (known basis) ----
        try:
            if have_holdings:
                kb = h[h['basis_known'] == True]  # noqa: E712
                if not kb.empty:
                    d_mv = sum((self._dec(v) for v in kb['market_value'].dropna()), Decimal(0))
                    d_cb = sum((self._dec(v) for v in kb['cost_basis'].dropna()), Decimal(0))
                    d_gl = sum((self._dec(v) for v in kb['gain_loss'].dropna()), Decimal(0))
                    identity = d_mv - d_cb
                    ok = abs(identity - d_gl) <= Decimal('0.005')
                    add("Σ G/L = Σ MV − Σ CB (portfolio identity)", ok,
                        f"ΣG/L {float(d_gl):,.4f} vs ΣMV−ΣCB {float(identity):,.4f}")
                else:
                    add("Σ G/L = Σ MV − Σ CB (portfolio identity)", 'SKIP', "No known-basis holdings")
            else:
                add("Σ G/L = Σ MV − Σ CB (portfolio identity)", 'SKIP', "No holdings loaded")
        except Exception as ex:
            add("Σ G/L = Σ MV − Σ CB (portfolio identity)", 'FAIL', f"check error: {ex}")

        # ---- 8. Engine totals = Decimal re-derivations ----
        try:
            if have_holdings:
                kb = h[h['basis_known'] == True]  # noqa: E712
                d_gl = sum((self._dec(v) for v in kb['gain_loss'].dropna()), Decimal(0)) if not kb.empty else Decimal(0)
                add("Total G/L = Σ per-holding G/L", close(float(d_gl), self.total_gain_loss, 1e-9, 0.005),
                    f"Decimal {float(d_gl):,.4f} vs engine {self.total_gain_loss:,.4f}")
                d_cb = sum((self._dec(v) for v in kb['cost_basis'].dropna()), Decimal(0)) if not kb.empty else Decimal(0)
                add("Total cost basis = Σ per-holding CB", close(float(d_cb), self.total_cost_basis, 1e-9, 0.005),
                    f"Decimal {float(d_cb):,.4f} vs engine {self.total_cost_basis:,.4f}")
            else:
                add("Total G/L = Σ per-holding G/L", 'SKIP', "No holdings loaded")
                add("Total cost basis = Σ per-holding CB", 'SKIP', "No holdings loaded")
        except Exception as ex:
            add("Total G/L = Σ per-holding G/L", 'FAIL', f"check error: {ex}")
            add("Total cost basis = Σ per-holding CB", 'FAIL', f"check error: {ex}")

        # ---- 9. Equity curve reconciles with the books ----
        try:
            if not self.equity_series.empty and have_holdings:
                live_syms = set(h[h['mv_source'] == 'live']['symbol'])
                live_mv = float(h[h['symbol'].isin(live_syms)]['market_value'].sum()) if live_syms else 0.0
                if live_mv > 0:
                    ratio = float(self.equity_series.iloc[-1]) / live_mv
                    add("Equity curve ends at live book value",
                        abs(ratio - 1.0) <= 0.005,
                        f"curve end ${self.equity_series.iloc[-1]:,.2f} vs live holdings ${live_mv:,.2f} (ratio {ratio:.6f})")
                else:
                    add("Equity curve ends at live book value", 'SKIP', "No live-priced holdings")
            else:
                add("Equity curve ends at live book value", 'SKIP', "No equity series (insufficient dated positions)")
        except Exception as ex:
            add("Equity curve ends at live book value", 'FAIL', f"check error: {ex}")

        # ---- 10. Returns are the equity series' pct_change (compounding proof) ----
        try:
            if have_returns and not self.equity_series.empty:
                r = self.returns_series
                d_prod = Decimal(1)
                for v in r.values:
                    d_prod *= (Decimal(1) + self._dec(v))
                start, end = self._dec(self.equity_series.iloc[0]), self._dec(self.equity_series.iloc[-1])
                ratio = end / start
                ok = abs(d_prod - ratio) <= Decimal('1e-8') * max(abs(d_prod), abs(ratio))
                add("Π(1+r) = V(end)/V(start) (compounding identity)", ok,
                    f"product {float(d_prod):.10f} vs value ratio {float(ratio):.10f}")
            else:
                add("Π(1+r) = V(end)/V(start) (compounding identity)", 'SKIP', "No returns series")
        except Exception as ex:
            add("Π(1+r) = V(end)/V(start) (compounding identity)", 'FAIL', f"check error: {ex}")

        # ---- 11. Max drawdown: Decimal walk vs cumprod algorithm ----
        try:
            if not self.equity_series.empty:
                peak = None
                worst_d = Decimal(0)
                for v in self.equity_series.values:
                    d = self._dec(v)
                    peak = d if peak is None or d > peak else peak
                    dd = (d - peak) / peak if peak != 0 else Decimal(0)
                    if dd < worst_d:
                        worst_d = dd
                engine_dd = self.max_drawdown()
                add("Max drawdown (Decimal walk = engine)", close(float(worst_d), engine_dd, 1e-9, 1e-9),
                    f"Decimal {float(worst_d):.10f} vs engine {engine_dd:.10f}")
            else:
                add("Max drawdown (Decimal walk = engine)", 'SKIP', "No equity series")
        except Exception as ex:
            add("Max drawdown (Decimal walk = engine)", 'FAIL', f"check error: {ex}")

        # ---- 12. Annualization identities (independent Decimal verification) ----
        try:
            if have_returns:
                s = self.portfolio_summary_stats()
                ann_ret, ann_vol = s['ann_return'], s['ann_volatility']
                if ann_vol > 0:
                    add("Sharpe = Ann.Return / Ann.Vol",
                        close(s['sharpe'], ann_ret / ann_vol, 1e-9, 1e-9),
                        f"Sharpe {s['sharpe']:.10f} vs {ann_ret:.10f}/{ann_vol:.10f} = {ann_ret / ann_vol:.10f}")
                else:
                    add("Sharpe = Ann.Return / Ann.Vol", 'SKIP', "Zero volatility")
                n = len(self.returns_series)
                d_vals = [self._dec(v) for v in self.returns_series.values]
                d_mean = sum(d_vals, Decimal(0)) / Decimal(n)
                add("Ann. return = daily mean × 252",
                    close(s['ann_return'], float(d_mean) * 252, 1e-9, 1e-12),
                    f"Decimal mean {float(d_mean):.12f} × 252 = {float(d_mean) * 252:.10f} vs {s['ann_return']:.10f}")
                # Sample standard deviation (ddof=1) recomputed in Decimal
                d_var = sum(((v - d_mean) ** 2 for v in d_vals), Decimal(0)) / Decimal(n - 1)
                d_std = float(d_var.sqrt()) if n > 1 else 0.0
                add("Ann. vol = sample daily std × √252",
                    close(s['ann_volatility'], d_std * math.sqrt(252), 1e-9, 1e-12),
                    f"Decimal std {d_std:.12f} × √252 = {d_std * math.sqrt(252):.10f} vs {s['ann_volatility']:.10f}")
            else:
                add("Sharpe = Ann.Return / Ann.Vol", 'SKIP', "No returns series")
                add("Ann. return = daily mean × 252", 'SKIP', "No returns series")
                add("Ann. vol = sample daily std × √252", 'SKIP', "No returns series")
        except Exception as ex:
            add("Sharpe = Ann.Return / Ann.Vol", 'FAIL', f"check error: {ex}")
            add("Ann. return = daily mean × 252", 'FAIL', f"check error: {ex}")
            add("Ann. vol = sample daily std × √252", 'FAIL', f"check error: {ex}")

        # ---- 13. VaR 95% = 5th percentile (independent sort + interpolation) ----
        try:
            if have_returns and len(self.returns_series) >= 2:
                vals = sorted(float(v) for v in self.returns_series.values)
                n = len(vals)
                pos = 0.05 * (n - 1)
                lo = int(math.floor(pos))
                hi = min(lo + 1, n - 1)
                frac = pos - lo
                manual = vals[lo] + (vals[hi] - vals[lo]) * frac
                engine_var = self.value_at_risk(0.95)
                add("VaR 95% (sorted interpolation = quantile)", close(manual, engine_var, 1e-9, 1e-12),
                    f"manual {manual:.10f} vs engine {engine_var:.10f}")
            else:
                add("VaR 95% (sorted interpolation = quantile)", 'SKIP', "Insufficient returns")
        except Exception as ex:
            add("VaR 95% (sorted interpolation = quantile)", 'FAIL', f"check error: {ex}")

        # ---- 14. Win rate and profit factor (Decimal recounts) ----
        try:
            if have_returns:
                r = self.returns_series
                pos = int((r > 0).sum())
                neg = int((r < 0).sum())
                wr = pos / (pos + neg) if (pos + neg) > 0 else 0.0
                add("Win rate = wins / (wins + losses)", close(wr, self.portfolio_summary_stats()['win_rate'], 1e-9, 1e-12),
                    f"{pos} wins / {neg} losses = {wr:.10f}")
                gains = sum((self._dec(v) for v in r[r > 0].values), Decimal(0))
                losses = sum((self._dec(v) for v in r[r < 0].values), Decimal(0))
                if losses != 0:
                    pf = float(gains / abs(losses))
                    add("Profit factor = Σwins / |Σlosses|", close(pf, self.profit_factor(), 1e-9, 1e-12),
                        f"Decimal {pf:.10f} vs engine {self.profit_factor():.10f}")
                else:
                    add("Profit factor = Σwins / |Σlosses|", 'SKIP', "No losing days")
            else:
                add("Win rate = wins / (wins + losses)", 'SKIP', "No returns series")
                add("Profit factor = Σwins / |Σlosses|", 'SKIP', "No returns series")
        except Exception as ex:
            add("Win rate = wins / (wins + losses)", 'FAIL', f"check error: {ex}")
            add("Profit factor = Σwins / |Σlosses|", 'FAIL', f"check error: {ex}")

        # ---- 15. Monthly returns compound from daily returns ----
        try:
            monthly = self.compounded_monthly_returns()
            if not monthly.empty:
                worst = 0.0
                for period_end, mret in monthly.items():
                    mask = (self.returns_series.index <= period_end)
                    in_month = self.returns_series[mask]
                    month_start = period_end.to_period('M').start_time
                    in_month = in_month[in_month.index >= month_start]
                    if in_month.empty:
                        continue
                    d_prod = Decimal(1)
                    for v in in_month.values:
                        d_prod *= (Decimal(1) + self._dec(v))
                    worst = max(worst, abs(float(d_prod) - 1.0 - float(mret)))
                add("Monthly returns = Π(1+daily) − 1", worst <= 1e-9,
                    f"largest deviation {worst:.2e} across {len(monthly)} months")
            else:
                add("Monthly returns = Π(1+daily) − 1", 'SKIP', "No returns series")
        except Exception as ex:
            add("Monthly returns = Π(1+daily) − 1", 'FAIL', f"check error: {ex}")

        # ---- 16. Attribution: Σ contributions = portfolio G/L ----
        try:
            attr = self.performance_attribution()
            if attr:
                d_attr = sum((self._dec(a['contribution_dollars']) for a in attr), Decimal(0))
                add("Attribution Σ = portfolio G/L", close(float(d_attr), self.total_gain_loss, 1e-9, 0.01),
                    f"Σ contributions ${float(d_attr):,.4f} vs total G/L ${self.total_gain_loss:,.4f}")
            else:
                add("Attribution Σ = portfolio G/L", 'SKIP', "No attribution data")
        except Exception as ex:
            add("Attribution Σ = portfolio G/L", 'FAIL', f"check error: {ex}")

        # ---- 17. HHI two independent computations ----
        try:
            if have_holdings and self.total_value > 0:
                w = h['market_value'].dropna() / self.total_value
                hhi_np = float((w ** 2).sum()) * 10000
                d_hhi = sum((self._dec(v) ** 2 for v in w), Decimal(0)) * 10000
                add("HHI = Σ w² (two methods)", close(float(d_hhi), hhi_np, 1e-9, 1e-6),
                    f"Decimal {float(d_hhi):.6f} vs vectorized {hhi_np:.6f}")
            else:
                add("HHI = Σ w² (two methods)", 'SKIP', "No valued holdings")
        except Exception as ex:
            add("HHI = Σ w² (two methods)", 'FAIL', f"check error: {ex}")

        # ---- data-quality notes (never silently dropped data) ----
        for note in getattr(self, '_audit_notes', []):
            add("Data note", 'WARN', note)

        self.math_audit = checks
        return checks

    def audit_summary(self):
        """(passed, failed, skipped) counts of the last math audit."""
        p = f = s = 0
        for c in getattr(self, 'math_audit', []):
            if c['status'] == 'PASS':
                p += 1
            elif c['status'] == 'FAIL':
                f += 1
            else:
                s += 1
        return p, f, s

    def compounded_monthly_returns(self):
        """Monthly returns computed by compounding daily returns."""
        if self.returns_series.empty:
            return pd.Series(dtype=float)
        return (1 + self.returns_series).resample('ME').prod() - 1

    def compounded_weekly_returns(self):
        """Weekly returns computed by compounding daily returns."""
        if self.returns_series.empty:
            return pd.Series(dtype=float)
        return (1 + self.returns_series).resample('W').prod() - 1

    # Time-range filter for charts: 1H, 1D, 1W, 1M, 3M, 6M, 1Y, ALL
    def filter_by_timerange(self, series_or_df, timerange='ALL'):
        if series_or_df is None or (hasattr(series_or_df, 'empty') and series_or_df.empty):
            return series_or_df
        tr_map = {'1H': pd.Timedelta(hours=1), '1D': pd.Timedelta(days=1), '1W': pd.Timedelta(weeks=1),
                  '1M': pd.Timedelta(days=30), '3M': pd.Timedelta(days=91), '6M': pd.Timedelta(days=182),
                  '1Y': pd.Timedelta(days=365), 'ALL': None}
        delta = tr_map.get(timerange.upper())
        if delta is None:
            return series_or_df
        cutoff = pd.Timestamp.now() - delta
        if hasattr(series_or_df, 'index') and hasattr(series_or_df.index, 'tz'):
            try:
                return series_or_df.loc[series_or_df.index >= cutoff]
            except Exception:
                return series_or_df
        return series_or_df

    # Core v20 methods (kept for full backward compatibility)
    def get_time_hierarchy(self):
        try:
            return self.conn.execute(
                "SELECT year, quarter, month, COUNT(*) as records, "
                "COUNT(DISTINCT symbol) as symbols "
                "FROM records GROUP BY year, quarter, month "
                "ORDER BY year DESC, quarter, month").df()
        except Exception:
            return pd.DataFrame()

    def correlation_matrix(self):
        return self.prices.corr() if not self.prices.empty else None

    # ====================== CHART HELPER: matplotlib → base64 ======================
    @staticmethod
    def _fig_to_base64(fig, dpi=120):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#121212", edgecolor="none")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    # ====================== CHART METHODS (matplotlib) ======================
    def chart_equity_curve(self, show_sma20=False, show_sma50=True, show_sma200=False,
                           show_bollinger=False, log_scale=False, show_drawdown_shade=False,
                           show_pct=False):
        key = ("equity_curve", show_sma20, show_sma50, show_sma200, show_bollinger,
               log_scale, show_drawdown_shade, show_pct)
        return self._chart_memo(key, lambda: self._chart_equity_curve_impl(
            show_sma20, show_sma50, show_sma200, show_bollinger, log_scale,
            show_drawdown_shade, show_pct))
    def _chart_equity_curve_impl(self, show_sma20=False, show_sma50=True, show_sma200=False,
                           show_bollinger=False, log_scale=False, show_drawdown_shade=False,
                           show_pct=False):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.set_facecolor("#1a1a2e")
        if not self.returns_series.empty:
            cum = (1 + self.returns_series).cumprod()
            if show_pct:
                # Total % return is measured from the base (1.0), not from the
                # first cumulative point (which already includes day 1's return)
                cum_dollars = (cum - 1) * 100
                y_fmt = lambda x, _: f"{x:+.1f}%"
                title_suffix = " (% Return)"
            elif self.total_value > 0:
                scale = self.total_value / cum.iloc[-1] if cum.iloc[-1] != 0 else 1
                cum_dollars = cum * scale
                y_fmt = lambda x, _: f"${x:,.0f}"
                title_suffix = ""
            else:
                cum_dollars = cum
                y_fmt = lambda x, _: f"{x:.4f}"
                title_suffix = " (Growth of $1)"
            ax.plot(cum_dollars.index, cum_dollars.values, color="#00ff9d", linewidth=2, label="Portfolio")
            ax.fill_between(cum_dollars.index, cum_dollars.values, alpha=0.1, color="#00ff9d")
            # Drawdown shading
            if show_drawdown_shade:
                running_max = cum_dollars.cummax()
                dd_mask = cum_dollars < running_max
                ax.fill_between(cum_dollars.index, cum_dollars.values, running_max.values,
                                where=dd_mask, alpha=0.2, color="#ff3366", label="Drawdown")
            # SMAs
            if show_sma20 and len(cum_dollars) > 20:
                ma20 = cum_dollars.rolling(20).mean()
                ax.plot(ma20.index, ma20.values, color="#00bfff", linewidth=1, alpha=0.7, linestyle="--", label="20d SMA")
            if show_sma50 and len(cum_dollars) > 50:
                ma50 = cum_dollars.rolling(50).mean()
                ax.plot(ma50.index, ma50.values, color="#ffd700", linewidth=1, alpha=0.7, linestyle="--", label="50d SMA")
            if show_sma200 and len(cum_dollars) > 200:
                ma200 = cum_dollars.rolling(200).mean()
                ax.plot(ma200.index, ma200.values, color="#ff9900", linewidth=1, alpha=0.7, linestyle="-.", label="200d SMA")
            # Bollinger bands
            if show_bollinger and len(cum_dollars) > 20:
                ma20_bb = cum_dollars.rolling(20).mean()
                std20 = cum_dollars.rolling(20).std()
                upper = ma20_bb + 2 * std20
                lower = ma20_bb - 2 * std20
                ax.plot(upper.index, upper.values, color="#9966ff", linewidth=0.8, alpha=0.5, linestyle=":")
                ax.plot(lower.index, lower.values, color="#9966ff", linewidth=0.8, alpha=0.5, linestyle=":")
                ax.fill_between(upper.index, upper.values, lower.values, alpha=0.05, color="#9966ff", label="Bollinger")
            # Peak / current annotations
            if not show_pct:
                peak_idx = cum_dollars.idxmax()
                peak_val = cum_dollars.max()
                ax.annotate(f"Peak: ${peak_val:,.0f}", xy=(peak_idx, peak_val),
                            xytext=(10, 10), textcoords='offset points',
                            color="#ffd700", fontsize=9, fontweight="bold",
                            arrowprops=dict(arrowstyle='->', color='#ffd700', lw=1))
                ax.plot(cum_dollars.index[-1], cum_dollars.iloc[-1], 'o', color="#00ff9d", markersize=8, zorder=5)
                ax.annotate(f"Now: ${cum_dollars.iloc[-1]:,.0f}", xy=(cum_dollars.index[-1], cum_dollars.iloc[-1]),
                            xytext=(-80, -20), textcoords='offset points',
                            color="#00ff9d", fontsize=9, fontweight="bold")
            total_ret = (cum.iloc[-1] - 1) * 100
            ax.set_xlabel(f"Total Return: {total_ret:+.1f}%  |  Period: {cum.index[0].strftime('%Y-%m-%d')} to {cum.index[-1].strftime('%Y-%m-%d')}", color="#888888", fontsize=9)
            import matplotlib.dates as mdates
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            fig.autofmt_xdate(rotation=45)
            if log_scale and not show_pct:
                ax.set_yscale('log')
            ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa", fontsize=8, loc='upper left')
        else:
            ax.text(0.5, 0.5, "Import data to see equity curve", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
            y_fmt = lambda x, _: f"${x:,.0f}"
            title_suffix = ""
        ax.set_title(f"PORTFOLIO EQUITY CURVE{title_suffix}", color="#00ff9d", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values():
            spine.set_color("#333333")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(y_fmt))
        ax.grid(True, alpha=0.1, color='#555555')
        return self._fig_to_base64(fig)

    def chart_correlation_matrix(self):
        return self._chart_memo("corr_matrix", self._chart_correlation_matrix_impl)
    def _chart_correlation_matrix_impl(self):
        corr = self.correlation_matrix()
        n = corr.shape[0] if corr is not None else 0
        # Scale figure size dynamically based on number of assets
        base = max(8, n * 0.6) if n > 1 else 8
        font_size = max(5, min(8, 100 // max(n, 1)))
        fig, ax = plt.subplots(figsize=(base, base * 0.8))
        ax.set_facecolor("#1a1a2e")
        if corr is not None and n > 1:
            im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(corr.columns, rotation=45, ha="right", color="#aaaaaa", fontsize=font_size)
            ax.set_yticklabels(corr.columns, color="#aaaaaa", fontsize=font_size)
            # Only show numbers if matrix isn't too large
            if n <= 25:
                num_font = max(4, min(7, 80 // max(n, 1)))
                for i in range(n):
                    for j in range(n):
                        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=num_font)
            fig.colorbar(im, ax=ax, shrink=0.8)
        else:
            ax.text(0.5, 0.5, "Need 2+ assets for correlation matrix", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("CORRELATION MATRIX", color="#ffd700", fontsize=14, fontweight="bold")
        fig.tight_layout()
        return self._fig_to_base64(fig)

    def chart_risk_radar(self):
        return self._chart_memo("risk_radar", self._chart_risk_radar_impl)
    def _chart_risk_radar_impl(self):
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        fig.patch.set_facecolor("#121212")
        ax.set_facecolor("#1a1a2e")
        if not self.returns_series.empty and not self.holdings.empty:
            # Annualized volatility as a 0-100 score (25% vol -> 25)
            vol = float(self.returns_series.std() * np.sqrt(252)) * 100
            n_assets = len(self.holdings)
            # Max drawdown of the equity curve (NOT of daily returns), as 0-100
            if not self.equity_series.empty:
                eq = self.equity_series
                max_dd = float(abs(((eq - eq.cummax()) / eq.cummax()).min())) * 100
            else:
                cum = (1 + self.returns_series).cumprod()
                max_dd = float(abs(((cum - cum.cummax()) / cum.cummax()).min())) * 100
            tail_risk = float(self.returns_series.quantile(0.05)) * -100 if len(self.returns_series) > 20 else 50
            concentration = 100 / max(n_assets, 1)
            liquidity = min(90, n_assets * 15)
            momentum = float(self.returns_series.tail(60).mean() * 252 * 100) if len(self.returns_series) > 60 else 50
            stability = max(0, min(100, 100 - vol))
            categories = ["Volatility", "Drawdown", "Tail Risk", "Concentration", "Liquidity", "Momentum", "Stability"]
            values = [min(100, max(0, v)) for v in [vol, max_dd, tail_risk, concentration, liquidity, abs(momentum), stability]]
        else:
            categories = ["Volatility", "Drawdown", "Tail Risk", "Concentration", "Liquidity", "Momentum", "Stability"]
            values = [0] * 7
        values.append(values[0])
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles.append(angles[0])
        ax.plot(angles, values, color="#00ff9d", linewidth=2)
        ax.fill(angles, values, alpha=0.25, color="#00ff9d")
        ax.set_thetagrids(np.degrees(angles[:-1]), categories, color="#aaaaaa", fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_title("RISK RADAR (from your data)", color="#00ff9d", fontsize=14, fontweight="bold", pad=20)
        ax.tick_params(colors="#555555")
        ax.grid(color="#333333")
        return self._fig_to_base64(fig)

    def chart_candlestick(self, period=120, show_sma20=False, show_sma50=False, show_volume=False, chart_type='candle'):
        key = ("candlestick", period, show_sma20, show_sma50, show_volume, chart_type)
        return self._chart_memo(key, lambda: self._chart_candlestick_impl(period, show_sma20, show_sma50, show_volume, chart_type))
    def _chart_candlestick_impl(self, period=120, show_sma20=False, show_sma50=False, show_volume=False, chart_type='candle'):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_facecolor("#1a1a2e")
        if not self.returns_series.empty:
            cum = (1 + self.returns_series).cumprod().tail(period)
            if chart_type == 'line':
                ax.plot(range(len(cum)), cum.values, color="#00ff9d", linewidth=2)
                ax.fill_between(range(len(cum)), cum.values, alpha=0.1, color="#00ff9d")
            elif chart_type == 'area':
                ax.fill_between(range(len(cum)), cum.values, alpha=0.4, color="#00ff9d")
                ax.plot(range(len(cum)), cum.values, color="#00ff9d", linewidth=1.5)
            else:
                for i in range(1, len(cum)):
                    color = "#00ff9d" if cum.iloc[i] >= cum.iloc[i - 1] else "#ff3366"
                    ax.bar(i, abs(cum.iloc[i] - cum.iloc[i - 1]), bottom=min(cum.iloc[i], cum.iloc[i - 1]), color=color, width=0.6, alpha=0.8)
                ax.plot(range(len(cum)), cum.values, color="#ffd700", linewidth=1, alpha=0.5)
            # SMA overlays
            if show_sma20 and len(cum) > 20:
                ma20 = pd.Series(cum.values).rolling(20).mean()
                ax.plot(range(len(cum)), ma20.values, color="#00bfff", linewidth=1, linestyle="--", alpha=0.7, label="20d SMA")
            if show_sma50 and len(cum) > 50:
                ma50 = pd.Series(cum.values).rolling(50).mean()
                ax.plot(range(len(cum)), ma50.values, color="#ffd700", linewidth=1, linestyle="--", alpha=0.7, label="50d SMA")
            # Volume bars on secondary axis
            if show_volume and len(cum) > 1:
                ax2 = ax.twinx()
                daily_ret = cum.pct_change().fillna(0).abs()
                colors_v = ["#00ff9d" if cum.iloc[i] >= cum.iloc[max(0, i-1)] else "#ff3366" for i in range(len(cum))]
                ax2.bar(range(len(cum)), daily_ret.values * 100, color=colors_v, alpha=0.2, width=0.4)
                ax2.set_ylim(0, daily_ret.max() * 500)
                ax2.tick_params(colors="#555555")
                ax2.set_ylabel("Activity", color="#555555", fontsize=8)
            if show_sma20 or show_sma50:
                ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa", fontsize=8)
        else:
            ax.text(0.5, 0.5, "Import data to see market graphs", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title(f"MARKET GRAPH (last {period}d)", color="#00ff9d", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        ax.grid(True, alpha=0.1, color='#555555')
        for spine in ax.spines.values():
            spine.set_color("#333333")
        return self._fig_to_base64(fig)

    # ====================== NON-CHART METHODS ======================
    def generate_diversification_score(self):
        if self.holdings.empty:
            return "DIVERSIFICATION SCORE: N/A\n\nNo holdings loaded. Import data first."
        n = len(self.holdings)
        asset_spread = min(10, n)
        corr = self.correlation_matrix()
        if corr is not None and corr.shape[0] > 1:
            avg_corr = (corr.values.sum() - corr.shape[0]) / (corr.shape[0] * (corr.shape[0] - 1)) if corr.shape[0] > 1 else 1.0
            corr_score = round(max(0, min(10, (1 - avg_corr) * 10)), 1)
        else:
            corr_score = 0.0
        vol_score = 0.0
        if not self.returns_series.empty:
            vol = float(self.returns_series.std() * np.sqrt(252))
            vol_score = round(max(0, min(10, (0.5 - vol) * 20)), 1)
        # Concentration is measured by MARKET VALUE (share counts are not money:
        # 1000 shares of a $1 stock is not 100x a 10-share $1000 stock)
        if not self.holdings.empty and self.total_value > 0 and 'market_value' in self.holdings.columns:
            mv = self.holdings['market_value'].dropna()
            max_pct = float(mv.max() / self.total_value) if not mv.empty and self.total_value > 0 else 1.0
        else:
            max_pct = 1.0
        concentration = round(max(0, min(10, (1 - max_pct) * 10)), 1)
        scores = {
            "Asset Count": float(asset_spread),
            "Correlation": corr_score,
            "Volatility": vol_score,
            "Concentration": concentration,
        }
        overall = round(sum(scores.values()) / len(scores) * 10, 0)
        lines = [f"DIVERSIFICATION SCORE: {int(overall)}/100\n"]
        for k, v in scores.items():
            bar = "█" * int(v) + "░" * (10 - int(v))
            lines.append(f"  {k:14s}  {bar}  {v}/10")
        return "\n".join(lines)

    def detect_market_regime(self):
        if not self.returns_series.empty:
            recent_vol = float(self.returns_series.tail(60).std() * np.sqrt(252))
            recent_ret = float(self.returns_series.tail(60).mean() * 252)
            if recent_ret > 0.10 and recent_vol < 0.20:
                regime = "BULL MARKET"
            elif recent_ret < -0.05:
                regime = "BEAR MARKET"
            else:
                regime = "SIDEWAYS / TRANSITIONAL"
            return (
                f"CURRENT REGIME: {regime}\n\n"
                f"60-day annualized return: {recent_ret:.1%}\n"
                f"60-day annualized volatility: {recent_vol:.1%}\n"
                f"Portfolio value: ${self.total_value:,.2f}\n"
                f"Assets tracked: {len(self.holdings)}"
            )
        return "CURRENT REGIME: UNKNOWN\n\nNo data loaded. Import a folder to detect market regime."

    def benchmark_comparison(self, benchmarks=None):
        if benchmarks is None:
            benchmarks = ['SPY', 'QQQ', 'IWM', 'BTC-USD']
        result = []
        try:
            # Standalone benchmark data via the cached fetch_daily_data helper
            for bm in benchmarks:
                try:
                    bm_data = fetch_daily_data(bm, period='5y')
                    if bm_data is None or bm_data.empty or 'Close' not in bm_data.columns:
                        continue
                    bm_close = bm_data['Close'].dropna()
                    if len(bm_close) < 2:
                        continue
                    bm_ret = bm_close.pct_change().dropna()
                    ann_r = float(bm_ret.mean() * 252)
                    ann_v = float(bm_ret.std() * np.sqrt(252))
                    total_r = float((bm_close.iloc[-1] / bm_close.iloc[0]) - 1)
                    if not self.returns_series.empty and len(bm_ret) > 10:
                        corr = float(self.returns_series.corr(bm_ret))
                        if np.isnan(corr):
                            corr = None
                    else:
                        corr = None
                    result.append({"symbol": bm, "ann_return": ann_r, "ann_vol": ann_v, "total_return": total_r, "correlation": corr})
                except Exception:
                    continue
        except Exception:
            pass
        return result

    def get_trade_log(self, limit=100):
        if self.master_df.empty:
            return []
        df = self.master_df.sort_values('date', ascending=False).head(limit)
        rows = []
        for _, r in df.iterrows():
            rows.append({
                "date": str(r.get('date', ''))[:10],
                "symbol": str(r.get('symbol', '')),
                "quantity": _safe_float(r.get('quantity'), 0),
                "price": _safe_float(r.get('price'), 0),
                "cost_basis": _safe_float(r.get('cost_basis'), 0),
                "gain_loss": _safe_float(r.get('gain_loss'), 0),
                "source": str(r.get('source_file', '')),
            })
        return rows

    def chart_benchmark_overlay(self, benchmarks=None, show_portfolio=True, timerange='ALL', show_corr_labels=False, show_spread=False):
        key = ("benchmark_overlay", tuple(benchmarks or ()), show_portfolio, timerange, show_corr_labels, show_spread)
        return self._chart_memo(key, lambda: self._chart_benchmark_overlay_impl(benchmarks, show_portfolio, timerange, show_corr_labels, show_spread))
    def _chart_benchmark_overlay_impl(self, benchmarks=None, show_portfolio=True, timerange='ALL', show_corr_labels=False, show_spread=False):
        if benchmarks is None:
            benchmarks = ['SPY', 'QQQ']
        # Map timerange — always use daily bars to keep stocks & crypto consistent
        # Download extra history then trim to desired window
        tr_map = {
            '1D': ('5d', '1d'), '1W': ('1mo', '1d'), '1M': ('3mo', '1d'),
            '3M': ('6mo', '1d'), '6M': ('1y', '1d'), '1Y': ('2y', '1d'),
            '5Y': ('max', '1d'), 'ALL': ('max', '1d'),
        }
        yf_period, yf_interval = tr_map.get(timerange.upper(), ('max', '1d'))
        # Number of trading days to keep for each range
        tr_days = {
            '1D': 1, '1W': 5, '1M': 21, '3M': 63, '6M': 126, '1Y': 252, '5Y': 1260,
        }
        tr_delta = {
            '1D': pd.Timedelta(days=3), '1W': pd.Timedelta(days=10), '1M': pd.Timedelta(days=35),
            '3M': pd.Timedelta(days=100), '6M': pd.Timedelta(days=200), '1Y': pd.Timedelta(days=380),
            '5Y': pd.Timedelta(days=1900),
        }
        # Color map for known symbols
        color_map = {
            'SPY': '#ffd700', 'QQQ': '#ff3366', 'IWM': '#00bfff', 'BTC-USD': '#ff9900',
            'DIA': '#9966ff', 'VTI': '#66ff66', 'GLD': '#cccc00', 'TLT': '#ff6699',
            'ARKK': '#ff66cc', 'XLF': '#66ccff', 'XLE': '#cc9933', 'XLK': '#33cccc',
        }
        fallback_colors = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4',
                           '#42d4f4', '#f032e6', '#bfef45', '#fabed4', '#469990']
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#0a0a0a')
        ax.set_facecolor('#121212')
        # Determine date range from portfolio data
        port_start = None
        if show_portfolio and not self.returns_series.empty:
            port_ret = self.returns_series.copy()
            delta = tr_delta.get(timerange.upper())
            if delta is not None:
                cutoff = pd.Timestamp.now() - delta
                port_ret = port_ret.loc[port_ret.index >= cutoff]
            if not port_ret.empty:
                cum = (1 + port_ret).cumprod()
                port_start = cum.index.min()
                ax.plot(cum.index, cum.values, color='#00ff9d', linewidth=2.5, label='Portfolio', zorder=5)
                ax.fill_between(cum.index, 1.0, cum.values, alpha=0.08, color='#00ff9d')
        if benchmarks:
            try:
                # Standalone benchmark overlay data via cached fetch_daily_data
                fb_idx = 0
                n_days = tr_days.get(timerange.upper())
                for bm in benchmarks:
                    try:
                        bm_raw = fetch_daily_data(bm, period=yf_period)
                        if bm_raw is None or bm_raw.empty or 'Close' not in bm_raw.columns:
                            continue
                        bm_ser = bm_raw['Close'].dropna()
                        if n_days is not None and len(bm_ser) > n_days:
                            bm_ser = bm_ser.iloc[-n_days:]
                        if len(bm_ser) > 1:
                            bm_ret = bm_ser.pct_change().dropna()
                            bm_cum = (1 + bm_ret).cumprod()
                            c = color_map.get(bm, fallback_colors[fb_idx % len(fallback_colors)])
                            if bm not in color_map:
                                fb_idx += 1
                            ax.plot(bm_cum.index, bm_cum.values, color=c, linewidth=1.5, label=bm, alpha=0.85)
                    except Exception:
                        continue
            except Exception:
                pass
        # Correlation labels & spread shading
        if (show_corr_labels or show_spread) and show_portfolio and not self.returns_series.empty and benchmarks:
            port_ret = self.returns_series.copy()
            delta = tr_delta.get(timerange.upper())
            if delta is not None:
                cutoff = pd.Timestamp.now() - delta
                port_ret = port_ret.loc[port_ret.index >= cutoff]
            if not port_ret.empty:
                port_cum = (1 + port_ret).cumprod()
                n_days_corr = tr_days.get(timerange.upper())
                fb_idx2 = 0
                for bm in benchmarks:
                    try:
                        bm_raw2 = fetch_daily_data(bm, period=yf_period)
                        if bm_raw2 is None or bm_raw2.empty or 'Close' not in bm_raw2.columns:
                            continue
                        bm_ser2 = bm_raw2['Close'].dropna()
                        if n_days_corr is not None and len(bm_ser2) > n_days_corr:
                            bm_ser2 = bm_ser2.iloc[-n_days_corr:]
                        bm_ret2 = bm_ser2.pct_change().dropna()
                        bm_cum2 = (1 + bm_ret2).cumprod()
                        corr_val = float(port_ret.corr(bm_ret2))
                        c2 = color_map.get(bm, fallback_colors[fb_idx2 % len(fallback_colors)])
                        if bm not in color_map:
                            fb_idx2 += 1
                        if show_corr_labels and not np.isnan(corr_val):
                            ax.annotate(f"ρ={corr_val:.2f}", xy=(bm_cum2.index[-1], bm_cum2.iloc[-1]),
                                        xytext=(5, 0), textcoords='offset points',
                                        color=c2, fontsize=8, fontweight='bold',
                                        bbox=dict(boxstyle='round,pad=0.2', facecolor='#1a1a2e', edgecolor=c2, alpha=0.8))
                        if show_spread:
                            common_idx = port_cum.index.intersection(bm_cum2.index)
                            if len(common_idx) > 5:
                                p_aligned = port_cum.reindex(common_idx)
                                b_aligned = bm_cum2.reindex(common_idx)
                                spread = p_aligned - b_aligned
                                ax.fill_between(common_idx, port_cum.reindex(common_idx).values,
                                                bm_cum2.reindex(common_idx).values, alpha=0.06, color=c2)
                    except Exception:
                        continue
        n_lines = len(ax.get_lines())
        range_label = timerange.upper() if timerange.upper() != 'ALL' else 'All Time'
        title = f'Portfolio vs Benchmarks — {range_label}' if n_lines > 1 else f'Cumulative Returns — {range_label}'
        ax.set_title(title, color='#ffffff', fontsize=14)
        ax.tick_params(colors='#888888')
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ncol = min(len(labels), 4)
            ax.legend(facecolor='#1a1a2e', edgecolor='#333333', labelcolor='#ffffff', fontsize=10, ncol=ncol, loc='upper left')
        ax.grid(True, alpha=0.15)
        ax.axhline(y=1.0, color='#555555', linewidth=0.8, linestyle='--', alpha=0.5)
        for spine in ax.spines.values(): spine.set_color('#333333')
        plt.tight_layout()
        return self._fig_to_base64(fig)

    def max_drawdown(self):
        return self._memo("max_drawdown", self._max_drawdown_impl)
    def _max_drawdown_impl(self):
        # Prefer the bookkeeping equity series; fall back to compounded returns
        if not self.equity_series.empty:
            eq = self.equity_series
            return float(((eq - eq.cummax()) / eq.cummax()).min())
        if self.returns_series.empty: return 0.0
        cum = (1 + self.returns_series).cumprod()
        return float(((cum - cum.cummax()) / cum.cummax()).min())

    def value_at_risk(self, confidence=0.95):
        return self._memo(("var", confidence), lambda: self._value_at_risk_impl(confidence))
    def _value_at_risk_impl(self, confidence=0.95):
        if self.returns_series.empty: return 0.0
        return float(self.returns_series.quantile(1 - confidence))

    def conditional_var(self, confidence=0.95):
        return self._memo(("cvar", confidence), lambda: self._conditional_var_impl(confidence))
    def _conditional_var_impl(self, confidence=0.95):
        if self.returns_series.empty: return 0.0
        var = self.value_at_risk(confidence)
        tail = self.returns_series[self.returns_series <= var]
        return float(tail.mean()) if not tail.empty else 0.0

    def beta_vs_market(self):
        return self._memo("beta", self._beta_vs_market_impl)
    def _beta_vs_market_impl(self):
        if self.returns_series.empty: return 0.0
        try:
            spy = self._spy_returns()
            if spy is None or spy.empty:
                return 0.0
            common = self.returns_series.index.intersection(spy.index)
            if len(common) < 30: return 0.0
            cov = np.cov(self.returns_series.loc[common], spy.loc[common])
            return float(cov[0, 1] / cov[1, 1]) if cov[1, 1] != 0 else 0.0
        except Exception:
            return 0.0

    def rolling_sharpe(self, window=60):
        if len(self.returns_series) < window: return pd.Series(dtype=float)
        roll_mean = self.returns_series.rolling(window).mean() * 252
        roll_std = self.returns_series.rolling(window).std() * np.sqrt(252)
        return (roll_mean / roll_std).dropna()

    def rolling_volatility(self, window=30):
        if len(self.returns_series) < window: return pd.Series(dtype=float)
        return (self.returns_series.rolling(window).std() * np.sqrt(252)).dropna()

    def top_gainers(self, n=5):
        if self.holdings.empty or 'gain_loss_pct' not in self.holdings.columns: return []
        df = self.holdings.dropna(subset=['gain_loss_pct']).nlargest(n, 'gain_loss_pct')
        return [{"symbol": r['symbol'], "gain_pct": r['gain_loss_pct'], "gain_dollar": _safe_optional_float(r.get('gain_loss')) or 0} for _, r in df.iterrows()]

    def top_losers(self, n=5):
        if self.holdings.empty or 'gain_loss_pct' not in self.holdings.columns: return []
        df = self.holdings.dropna(subset=['gain_loss_pct']).nsmallest(n, 'gain_loss_pct')
        return [{"symbol": r['symbol'], "gain_pct": r['gain_loss_pct'], "gain_dollar": _safe_optional_float(r.get('gain_loss')) or 0} for _, r in df.iterrows()]

    def portfolio_summary_stats(self):
        return self._memo("summary_stats", self._portfolio_summary_stats_impl)
    def _portfolio_summary_stats_impl(self):
        s = {"total_value": self.total_value, "num_holdings": len(self.holdings) if not self.holdings.empty else 0}
        s["total_gain_loss"] = self.total_gain_loss
        s["total_cost_basis"] = self.total_cost_basis
        if not self.returns_series.empty:
            s["ann_return"] = float(self.returns_series.mean() * 252)
            s["ann_volatility"] = float(self.returns_series.std() * np.sqrt(252))
            s["max_drawdown"] = self.max_drawdown()
            # Sharpe/Sortino/Calmar computed from our own audited inputs so the
            # ratios are exactly reproducible (rf = 0):
            #   Sharpe = ann_return / ann_vol
            s["sharpe"] = s["ann_return"] / s["ann_volatility"] if s["ann_volatility"] > 0 else 0.0
            neg = self.returns_series[self.returns_series < 0]
            downside = float(neg.std() * np.sqrt(252)) if len(neg) > 1 else 0.0
            s["sortino"] = s["ann_return"] / downside if downside > 0 else 0.0
            s["calmar"] = s["ann_return"] / abs(s["max_drawdown"]) if s["max_drawdown"] < 0 else 0.0
            s["var_95"] = self.value_at_risk(0.95)
            s["cvar_95"] = self.conditional_var(0.95)
            s["best_day"] = float(self.returns_series.max())
            s["worst_day"] = float(self.returns_series.min())
            pos = int((self.returns_series > 0).sum())
            neg_days = int((self.returns_series < 0).sum())
            s["positive_days"] = pos
            s["negative_days"] = neg_days
            s["win_rate"] = pos / max(1, pos + neg_days)
            s["skewness"] = _safe_float(self.returns_series.skew())
            s["kurtosis"] = _safe_float(self.returns_series.kurtosis())
        else:
            for k in ["ann_return","ann_volatility","max_drawdown","sharpe","sortino","calmar","var_95","cvar_95","best_day","worst_day","positive_days","negative_days","win_rate","skewness","kurtosis"]:
                s[k] = 0
        s["total_gain_pct"] = (s["total_gain_loss"] / s["total_cost_basis"] * 100) if s["total_cost_basis"] > 0 else 0
        return s

    def holdings_with_weights(self):
        if self.holdings.empty: return []
        rows = []
        for _, row in self.holdings.iterrows():
            sym = row['symbol']
            qty = _safe_float(row.get('quantity'), 0.0)
            # Price/market value come from the holdings table (the books);
            # live prices, snapshot values and unknowns are already resolved there
            price = _safe_optional_float(row.get('price'))
            mv = _safe_optional_float(row.get('market_value'))
            if mv is None:
                mv = qty * (price or 0.0)
            weight = _safe_optional_float(row.get('weight_pct'))
            if weight is None:
                weight = (mv / self.total_value * 100) if (mv is not None and self.total_value > 0) else 0.0
            gl = _safe_optional_float(row.get('gain_loss'))
            gl_pct = _safe_optional_float(row.get('gain_loss_pct'))
            cb = _safe_optional_float(row.get('cost_basis'))
            basis_known = bool(row.get('basis_known', False))
            rows.append({"symbol": sym, "quantity": qty, "price": price if price is not None else 0.0,
                         "market_value": mv if mv is not None else 0.0, "weight": weight if weight is not None else 0.0,
                         "cost_basis": cb if cb is not None else 0.0,
                         "gain_loss": gl if gl is not None else 0.0,
                         "gain_loss_pct": gl_pct if gl_pct is not None else 0.0,
                         "basis_known": basis_known})
        return sorted(rows, key=lambda x: x['market_value'], reverse=True)

    def drawdown_series(self):
        if not self.equity_series.empty:
            eq = self.equity_series
            return (eq - eq.cummax()) / eq.cummax()
        if self.returns_series.empty: return pd.Series(dtype=float)
        cum = (1 + self.returns_series).cumprod()
        return (cum - cum.cummax()) / cum.cummax()

    def performance_attribution(self):
        """Bookkeeping attribution: per-symbol gain/loss from the books.

        contribution_dollars = MV − CB (exactly what the position earned),
        and Σ contribution_dollars = portfolio G/L by construction.
        'return' is the position's return on cost; 'weight' its share of
        portfolio value; 'contribution' = return × weight (relative view).
        """
        if self.holdings.empty: return []
        results = []
        total_cb = self.total_cost_basis
        for _, row in self.holdings.iterrows():
            sym = row['symbol']
            mv = _safe_optional_float(row.get('market_value'))
            cb = _safe_optional_float(row.get('cost_basis'))
            gl = _safe_optional_float(row.get('gain_loss'))
            if mv is None:
                continue
            weight = mv / self.total_value if self.total_value > 0 else 0.0
            if cb is not None and cb > 1e-9 and gl is not None:
                ret = gl / cb
                contribution_dollars = gl
            else:
                ret = 0.0
                contribution_dollars = 0.0
            contribution_pct_of_cost = (contribution_dollars / total_cb) if total_cb > 0 else 0.0
            results.append({"symbol": sym, "return": ret, "weight": weight,
                            "contribution": ret * weight,
                            "contribution_dollars": contribution_dollars,
                            "contribution_pct_of_cost": contribution_pct_of_cost})
        return sorted(results, key=lambda x: abs(x['contribution_dollars']), reverse=True)

    def sector_breakdown(self):
        return self._memo("sector_breakdown", self._sector_breakdown_impl)
    def _sector_breakdown_impl(self):
        if self.holdings.empty: return {}
        sectors = {}
        for _, row in self.holdings.iterrows():
            # Prefer the asset_type already in the records (no network call);
            # fall back to yfinance info only when the records lack it.
            sector = None
            if 'asset_type' in row.index and pd.notna(row.get('asset_type')):
                at = str(row.get('asset_type')).strip()
                if at and at.lower() not in ('nan', 'none', ''):
                    sector = at
            if sector is None:
                try:
                    info = yf.Ticker(row['symbol']).info
                    sector = info.get('sector', 'Unknown') or 'Unknown'
                except Exception:
                    sector = 'Unknown'
            qty = float(row.get('quantity', 0) or 0)
            price = 0
            if not self.prices.empty and self.prices.ndim == 2 and row['symbol'] in self.prices.columns:
                col = self.prices[row['symbol']].dropna()
                price = float(col.iloc[-1]) if not col.empty else 0
            sectors[sector] = sectors.get(sector, 0) + qty * price
        total = sum(sectors.values())
        return {k: {"value": v, "pct": v / total * 100 if total > 0 else 0} for k, v in sorted(sectors.items(), key=lambda x: -x[1])}

    def chart_drawdown(self, show_dollar=False, show_underwater=False, show_recovery_bands=False):
        key = ("drawdown", show_dollar, show_underwater, show_recovery_bands)
        return self._chart_memo(key, lambda: self._chart_drawdown_impl(show_dollar, show_underwater, show_recovery_bands))
    def _chart_drawdown_impl(self, show_dollar=False, show_underwater=False, show_recovery_bands=False):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.set_facecolor("#1a1a2e")
        dd = self.drawdown_series()
        if not dd.empty:
            if show_dollar and self.total_value > 0:
                # Dollar drawdown straight from the bookkeeping equity series
                if not self.equity_series.empty:
                    eq = self.equity_series
                else:
                    cum = (1 + self.returns_series).cumprod()
                    scale = self.total_value / cum.iloc[-1] if cum.iloc[-1] != 0 else 1
                    eq = cum * scale
                dd_vals = eq - eq.cummax()
                ax.fill_between(dd_vals.index, dd_vals.values, 0, color="#ff3366", alpha=0.4)
                ax.plot(dd_vals.index, dd_vals.values, color="#ff3366", linewidth=1.5)
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
                title_extra = " (Dollar)"
            else:
                ax.fill_between(dd.index, dd.values, 0, color="#ff3366", alpha=0.4)
                ax.plot(dd.index, dd.values, color="#ff3366", linewidth=1.5)
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0%}"))
                title_extra = " (%)"
            # Underwater periods shading
            if show_underwater:
                in_dd = dd < -0.001
                start = None
                for i, (idx, val) in enumerate(zip(dd.index, in_dd)):
                    if val and start is None:
                        start = idx
                    elif not val and start is not None:
                        ax.axvspan(start, idx, alpha=0.08, color="#ff9900")
                        start = None
            # Recovery bands (mark max drawdown point)
            if show_recovery_bands:
                min_dd_idx = dd.idxmin()
                min_dd_val = dd.min()
                ax.axvline(min_dd_idx, color="#ffd700", linewidth=1, linestyle=":", alpha=0.7)
                ax.annotate(f"Max DD: {min_dd_val:.1%}", xy=(min_dd_idx, min_dd_val),
                            xytext=(10, -15), textcoords='offset points',
                            color="#ffd700", fontsize=9, fontweight="bold",
                            arrowprops=dict(arrowstyle='->', color='#ffd700', lw=1))
                # Mark recovery points (where DD returns to 0 after significant drops)
                recovered = (dd.shift(1) < -0.02) & (dd >= -0.001)
                for idx in dd.index[recovered]:
                    ax.axvline(idx, color="#00ff9d", linewidth=0.5, linestyle=":", alpha=0.4)
        else:
            ax.text(0.5, 0.5, "Import data to see drawdown", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
            title_extra = ""
        ax.set_title(f"DRAWDOWN CHART{title_extra}", color="#ff3366", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        ax.grid(True, alpha=0.1, color='#555555')
        for spine in ax.spines.values(): spine.set_color("#333333")
        return self._fig_to_base64(fig)

    def chart_holdings_bar(self, mode='$'):
        return self._chart_memo(("holdings_bar", mode), lambda: self._chart_holdings_bar_impl(mode))
    def _chart_holdings_bar_impl(self, mode='$'):
        fig, ax = plt.subplots(figsize=(9, max(5, 0.35 * len(self.holdings_with_weights() or []))))
        ax.set_facecolor("#1a1a2e")
        hw = self.holdings_with_weights()
        if hw:
            syms = [r['symbol'] for r in hw]
            if mode == '%':
                vals = [r['weight'] for r in hw]
                title_text = "HOLDINGS BY WEIGHT (%)"
                fmt_func = lambda x, _: f"{x:.1f}%"
            elif mode == 'gl':
                vals = [r['gain_loss'] for r in hw]
                title_text = "HOLDINGS BY GAIN/LOSS ($)"
                fmt_func = lambda x, _: f"${x:,.0f}"
            elif mode == 'gl%':
                vals = [r['gain_loss_pct'] for r in hw]
                title_text = "HOLDINGS BY GAIN/LOSS (%)"
                fmt_func = lambda x, _: f"{x:+.1f}%"
            elif mode == 'cb':
                vals = [r['cost_basis'] for r in hw]
                title_text = "HOLDINGS BY COST BASIS ($)"
                fmt_func = lambda x, _: f"${x:,.0f}"
            else:
                vals = [r['market_value'] for r in hw]
                title_text = "HOLDINGS BY MARKET VALUE ($)"
                fmt_func = lambda x, _: f"${x:,.0f}"
            if mode in ('gl', 'gl%'):
                colors = ["#00ff9d" if v >= 0 else "#ff3366" for v in vals]
            else:
                colors = ["#00ff9d" if r.get('gain_loss', 0) >= 0 else "#ff3366" for r in hw]
            bars = ax.barh(syms[::-1], vals[::-1], color=colors[::-1], edgecolor="#333333")
            for bar, val in zip(bars, vals[::-1]):
                if mode == '%':
                    label = f"{val:.1f}%"
                elif mode == 'gl':
                    label = f"${val:+,.0f}"
                elif mode == 'gl%':
                    label = f"{val:+.1f}%"
                elif mode == 'cb':
                    label = f"${val:,.0f}"
                else:
                    label = f"${val:,.0f}"
                x_pos = bar.get_width() + abs(max(vals, key=abs)) * 0.01 if bar.get_width() >= 0 else bar.get_width() - abs(max(vals, key=abs)) * 0.05
                ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                        label, va='center', color='#aaaaaa', fontsize=8)
            if mode in ('gl', 'gl%'):
                ax.axvline(0, color="#ffffff", linewidth=0.5, alpha=0.3)
        else:
            ax.text(0.5, 0.5, "Import data to see holdings", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
            title_text = "HOLDINGS"
            fmt_func = lambda x, _: f"${x:,.0f}"
        ax.set_title(title_text, color="#ffd700", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_func))
        for spine in ax.spines.values(): spine.set_color("#333333")
        return self._fig_to_base64(fig)

    def chart_returns_histogram(self, show_kde=False, show_cvar=False, show_normal=False, log_returns=False):
        key = ("returns_hist", show_kde, show_cvar, show_normal, log_returns)
        return self._chart_memo(key, lambda: self._chart_returns_histogram_impl(show_kde, show_cvar, show_normal, log_returns))
    def _chart_returns_histogram_impl(self, show_kde=False, show_cvar=False, show_normal=False, log_returns=False):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.set_facecolor("#1a1a2e")
        if not self.returns_series.empty:
            rets = np.log(1 + self.returns_series) if log_returns else self.returns_series
            ax.hist(rets.values, bins=50, color="#00ff9d", alpha=0.7, edgecolor="#333333", density=show_kde or show_normal)
            ax.axvline(rets.mean(), color="#ffd700", linewidth=2, linestyle="--", label=f"Mean: {rets.mean():.4f}")
            ax.axvline(0, color="#ffffff", linewidth=1, alpha=0.5)
            var = self.value_at_risk()
            ax.axvline(var, color="#ff3366", linewidth=2, linestyle="--", label=f"VaR 95%: {var:.4f}")
            if show_cvar:
                cvar = self.conditional_var()
                ax.axvline(cvar, color="#ff9900", linewidth=2, linestyle="-.", label=f"CVaR 95%: {cvar:.4f}")
            if show_kde:
                from scipy.stats import gaussian_kde
                try:
                    kde = gaussian_kde(rets.dropna().values)
                    x_range = np.linspace(rets.min(), rets.max(), 200)
                    ax.plot(x_range, kde(x_range), color="#00bfff", linewidth=2, label="KDE")
                except Exception:
                    pass
            if show_normal:
                from scipy.stats import norm
                x_range = np.linspace(rets.min(), rets.max(), 200)
                ax.plot(x_range, norm.pdf(x_range, rets.mean(), rets.std()), color="#9966ff", linewidth=1.5, linestyle=":", label="Normal fit")
            ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa", fontsize=8)
        else:
            ax.text(0.5, 0.5, "Import data to see returns distribution", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        title = "LOG RETURNS DISTRIBUTION" if log_returns else "RETURNS DISTRIBUTION"
        ax.set_title(title, color="#00ff9d", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values(): spine.set_color("#333333")
        return self._fig_to_base64(fig)

    def chart_sector_pie(self):
        return self._chart_memo("sector_pie", self._chart_sector_pie_impl)
    def _chart_sector_pie_impl(self):
        fig, ax = plt.subplots(figsize=(7, 7))
        fig.patch.set_facecolor("#121212")
        sectors = self.sector_breakdown()
        if sectors and any(v['value'] > 0 for v in sectors.values()):
            labels = list(sectors.keys())
            sizes = [v['value'] for v in sectors.values()]
            palette = ["#00ff9d","#ffd700","#ff3366","#00bfff","#ff9900","#9966ff","#ff6699","#33ccff","#ffcc00","#66ff66"]
            colors = [palette[i % len(palette)] for i in range(len(labels))]
            ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90, textprops={'color': '#ffffff', 'fontsize': 10})
        else:
            ax.text(0.5, 0.5, "Import data for sector breakdown", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("SECTOR ALLOCATION", color="#ffd700", fontsize=14, fontweight="bold")
        return self._fig_to_base64(fig)

    def chart_rolling_sharpe(self, window=60, show_sortino=False, show_avg=False):
        key = ("rolling_sharpe", window, show_sortino, show_avg)
        return self._chart_memo(key, lambda: self._chart_rolling_sharpe_impl(window, show_sortino, show_avg))
    def _chart_rolling_sharpe_impl(self, window=60, show_sortino=False, show_avg=False):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.set_facecolor("#1a1a2e")
        rs = self.rolling_sharpe(window)
        if not rs.empty:
            ax.plot(rs.index, rs.values, color="#00ff9d", linewidth=1.5, label=f"{window}d Sharpe")
            ax.axhline(0, color="#ff3366", linewidth=1, linestyle="--", alpha=0.7)
            ax.axhline(1, color="#ffd700", linewidth=1, linestyle="--", alpha=0.5, label="Good (1.0)")
            ax.fill_between(rs.index, rs.values, 0, where=(rs.values > 0), alpha=0.15, color="#00ff9d")
            ax.fill_between(rs.index, rs.values, 0, where=(rs.values < 0), alpha=0.15, color="#ff3366")
            if show_avg:
                avg_val = rs.mean()
                ax.axhline(avg_val, color="#00bfff", linewidth=1, linestyle="-.", alpha=0.7, label=f"Avg: {avg_val:.2f}")
            if show_sortino and not self.returns_series.empty:
                neg_ret = self.returns_series.copy()
                neg_ret[neg_ret > 0] = 0
                roll_down = neg_ret.rolling(window).std() * np.sqrt(252)
                roll_mean = self.returns_series.rolling(window).mean() * 252
                roll_sort = (roll_mean / roll_down).replace([np.inf, -np.inf], np.nan).dropna()
                if not roll_sort.empty:
                    ax.plot(roll_sort.index, roll_sort.values, color="#ff9900", linewidth=1, alpha=0.7, label=f"{window}d Sortino")
            ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa", fontsize=8)
        else:
            ax.text(0.5, 0.5, f"Need {window}+ days for rolling Sharpe", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title(f"ROLLING SHARPE RATIO ({window}-day)", color="#00ff9d", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values(): spine.set_color("#333333")
        return self._fig_to_base64(fig)

    def chart_rolling_volatility(self, window=30, show_bands=False, show_regime=False):
        key = ("rolling_vol", window, show_bands, show_regime)
        return self._chart_memo(key, lambda: self._chart_rolling_volatility_impl(window, show_bands, show_regime))
    def _chart_rolling_volatility_impl(self, window=30, show_bands=False, show_regime=False):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.set_facecolor("#1a1a2e")
        rv = self.rolling_volatility(window)
        if not rv.empty:
            ax.plot(rv.index, rv.values, color="#ff9900", linewidth=1.5, label=f"{window}d Vol")
            ax.fill_between(rv.index, rv.values, alpha=0.2, color="#ff9900")
            avg_vol = rv.mean()
            ax.axhline(avg_vol, color="#ffd700", linewidth=1, linestyle="--", label=f"Avg: {avg_vol:.1%}")
            if show_bands:
                std_vol = rv.std()
                ax.axhline(avg_vol + std_vol, color="#ff3366", linewidth=0.8, linestyle=":", alpha=0.6, label=f"+1σ: {avg_vol+std_vol:.1%}")
                ax.axhline(max(0, avg_vol - std_vol), color="#00ff9d", linewidth=0.8, linestyle=":", alpha=0.6, label=f"-1σ: {max(0,avg_vol-std_vol):.1%}")
            if show_regime:
                high_thresh = avg_vol + rv.std()
                low_thresh = max(0, avg_vol - rv.std() * 0.5)
                ax.fill_between(rv.index, 0, rv.values, where=(rv.values > high_thresh), alpha=0.1, color="#ff3366", label="High Vol")
                ax.fill_between(rv.index, 0, rv.values, where=(rv.values < low_thresh), alpha=0.1, color="#00ff9d", label="Low Vol")
            ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa", fontsize=8)
        else:
            ax.text(0.5, 0.5, "Need 30+ days for rolling volatility", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("ROLLING VOLATILITY (30-day)", color="#ff9900", fontsize=14, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.tick_params(colors="#aaaaaa")
        for spine in ax.spines.values(): spine.set_color("#333333")
        return self._fig_to_base64(fig)

    def chart_monthly_heatmap(self):
        return self._chart_memo("monthly_heatmap", self._chart_monthly_heatmap_impl)
    def _chart_monthly_heatmap_impl(self):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_facecolor("#1a1a2e")
        if not self.returns_series.empty:
            monthly = self.compounded_monthly_returns()
            if len(monthly) > 3:
                years = sorted(monthly.index.year.unique())
                grid = np.full((len(years), 12), np.nan)
                for dt, ret in monthly.items():
                    grid[years.index(dt.year), dt.month - 1] = ret
                im = ax.imshow(grid, cmap="RdYlGn", aspect="auto", vmin=-0.15, vmax=0.15)
                ax.set_xticks(range(12))
                ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], color="#aaaaaa", fontsize=9)
                ax.set_yticks(range(len(years)))
                ax.set_yticklabels(years, color="#aaaaaa", fontsize=9)
                for i in range(len(years)):
                    for j in range(12):
                        v = grid[i, j]
                        if not np.isnan(v):
                            ax.text(j, i, f"{v:.1%}", ha="center", va="center", color="white", fontsize=8)
                fig.colorbar(im, ax=ax, shrink=0.7)
            else:
                ax.text(0.5, 0.5, "Need more data for heatmap", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, "Import data for monthly heatmap", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("MONTHLY RETURNS HEATMAP", color="#ffd700", fontsize=14, fontweight="bold")
        return self._fig_to_base64(fig)

    # ====================== ENGINE METHODS ======================
    def profit_factor(self):
        return self._memo("profit_factor", self._profit_factor_impl)
    def _profit_factor_impl(self):
        if self.returns_series.empty: return 0.0
        gains = self.returns_series[self.returns_series > 0].sum()
        losses = abs(self.returns_series[self.returns_series < 0].sum())
        return float(gains / losses) if losses > 0 else 0.0

    def win_loss_streaks(self):
        return self._memo("win_loss_streaks", self._win_loss_streaks_impl)
    def _win_loss_streaks_impl(self):
        """Consecutive winning/losing days. Zero-return days are neutral:
        they break streaks but count as neither wins nor losses."""
        if self.returns_series.empty:
            return {"longest_win": 0, "longest_loss": 0, "current_streak": 0, "current_type": "N/A"}
        signs = (self.returns_series > 0).astype(int)
        max_win, max_loss, cur, cur_type = 0, 0, 0, "N/A"
        for i, v in enumerate(signs):
            if self.returns_series.iloc[i] == 0:
                # flat day: streak ends, is not a win or a loss
                cur, cur_type = 0, "N/A"
                continue
            if v == 1:
                if cur_type == "win":
                    cur += 1
                else:
                    cur_type, cur = "win", 1
                max_win = max(max_win, cur)
            else:
                if cur_type == "loss":
                    cur += 1
                else:
                    cur_type, cur = "loss", 1
                max_loss = max(max_loss, cur)
        return {"longest_win": max_win, "longest_loss": max_loss, "current_streak": cur, "current_type": cur_type}

    def recovery_time(self):
        return self._memo("recovery_time", self._recovery_time_impl)
    def _recovery_time_impl(self):
        """Drawdown durations. Completed drawdowns are measured peak-to-recovery;
        the current (possibly ongoing) drawdown is reported separately and is
        included in the max when it is the longest. avg_recovery_days is the
        mean duration of completed drawdowns."""
        base = {"max_recovery_days": 0, "avg_recovery_days": 0.0,
                "currently_in_drawdown": False, "current_dd_days": 0}
        if self.equity_series.empty and self.returns_series.empty:
            return base
        if not self.equity_series.empty:
            eq = self.equity_series
        else:
            eq = (1 + self.returns_series).cumprod()
        peak = eq.cummax()
        in_dd = eq < peak
        durations = []
        cur_dd = 0
        for v in in_dd:
            if v:
                cur_dd += 1
            else:
                if cur_dd > 0:
                    durations.append(cur_dd)
                cur_dd = 0
        currently = bool(in_dd.iloc[-1]) if len(in_dd) > 0 else False
        max_rec = max(durations) if durations else 0
        if currently and cur_dd > max_rec:
            max_rec = cur_dd  # ongoing drawdown is the longest so far
        avg_rec = float(np.mean(durations)) if durations else 0.0
        return {"max_recovery_days": int(max_rec), "avg_recovery_days": avg_rec,
                "currently_in_drawdown": currently, "current_dd_days": int(cur_dd)}

    def portfolio_health_score(self):
        return self._memo("health_score", self._portfolio_health_score_impl)
    def _portfolio_health_score_impl(self):
        score = 50
        details = {}
        if not self.returns_series.empty:
            stats = self.portfolio_summary_stats()
            sharpe = stats["sharpe"]
            sortino = stats["sortino"]
            vol = stats["ann_volatility"]
            dd = abs(self.max_drawdown())
            pf = self.profit_factor()
            wl = self.win_loss_streaks()
            sharpe_score = min(20, max(0, int(sharpe * 10)))
            sortino_score = min(15, max(0, int(sortino * 7)))
            vol_score = min(15, max(0, int((0.5 - vol) * 30)))
            dd_score = min(15, max(0, int((0.3 - dd) * 50)))
            pf_score = min(15, max(0, int(pf * 7)))
            n = len(self.holdings) if not self.holdings.empty else 0
            div_score = min(10, n)
            streak_score = min(10, wl['longest_win'])
            score = max(0, min(100, sharpe_score + sortino_score + vol_score + dd_score + pf_score + div_score + streak_score))
            details = {"sharpe_pts": sharpe_score, "sortino_pts": sortino_score, "vol_pts": vol_score,
                        "dd_pts": dd_score, "pf_pts": pf_score, "div_pts": div_score, "streak_pts": streak_score,
                        "sharpe": sharpe, "sortino": sortino, "vol": vol, "max_dd": dd, "profit_factor": pf}
        else:
            details = {"sharpe_pts": 0, "sortino_pts": 0, "vol_pts": 0, "dd_pts": 0, "pf_pts": 0, "div_pts": 0, "streak_pts": 0,
                        "sharpe": 0, "sortino": 0, "vol": 0, "max_dd": 0, "profit_factor": 0}
        grade = "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 50 else "D" if score >= 35 else "F"
        return {"score": score, "grade": grade, "details": details}

    def correlation_deep_dive(self):
        if self.prices.empty or self.prices.ndim != 2 or len(self.prices.columns) < 2:
            return {"pairs": [], "avg_corr": 0, "most_correlated": ("N/A", "N/A", 0), "least_correlated": ("N/A", "N/A", 0)}
        corr = self.prices.corr()
        pairs = []
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                c = float(corr.iloc[i, j])
                pairs.append({"a": corr.columns[i], "b": corr.columns[j], "corr": c})
        pairs.sort(key=lambda x: abs(x['corr']), reverse=True)
        avg_c = sum(p['corr'] for p in pairs) / max(1, len(pairs))
        most = (pairs[0]['a'], pairs[0]['b'], pairs[0]['corr']) if pairs else ("N/A", "N/A", 0)
        least = (pairs[-1]['a'], pairs[-1]['b'], pairs[-1]['corr']) if pairs else ("N/A", "N/A", 0)
        return {"pairs": pairs[:20], "avg_corr": avg_c, "most_correlated": most, "least_correlated": least}

    def _spy_returns(self):
        """Cached SPY daily returns (shared by beta/alpha/information ratio)."""
        cached = getattr(self, '_spy_ret_cache', None)
        if cached is not None:
            return cached
        ret = None
        try:
            spy_dl = fetch_daily_data("SPY", period="5y")
            if spy_dl is not None and not spy_dl.empty:
                close = spy_dl['Close'] if 'Close' in spy_dl.columns else spy_dl.iloc[:, 0]
                ret = close.pct_change().dropna()
        except Exception:
            ret = None
        self._spy_ret_cache = ret
        return ret

    def risk_adjusted_returns(self):
        return self._memo("risk_adjusted", self._risk_adjusted_returns_impl)
    def _risk_adjusted_returns_impl(self):
        s = {}
        if not self.returns_series.empty:
            stats = self.portfolio_summary_stats()
            s["ann_return"] = stats["ann_return"]
            s["ann_vol"] = stats["ann_volatility"]
            s["sharpe"] = stats["sharpe"]
            s["sortino"] = stats["sortino"]
            s["calmar"] = stats["calmar"]
            s["max_dd"] = self.max_drawdown()
            s["profit_factor"] = self.profit_factor()
            s["var_95"] = self.value_at_risk(0.95)
            s["cvar_95"] = self.conditional_var(0.95)
            s["beta"] = self.beta_vs_market()
            # CAPM: rf = 2%, market return = actual SPY annualized return
            spy = self._spy_returns()
            spy_ann = float(spy.mean() * 252) if spy is not None and not spy.empty else 0.10
            rf = 0.02
            alpha = s["ann_return"] - (rf + s["beta"] * (spy_ann - rf))
            s["alpha"] = alpha
            s["market_ann_return"] = spy_ann
            s["treynor"] = (s["ann_return"] - rf) / s["beta"] if s["beta"] != 0 else 0
            # TRUE information ratio: (portfolio − SPY) / tracking error, annualized
            ir = 0.0
            if spy is not None and not spy.empty:
                common = self.returns_series.index.intersection(spy.index)
                if len(common) > 30:
                    active = self.returns_series.loc[common] - spy.loc[common]
                    te = float(active.std() * np.sqrt(252))
                    ir = float(active.mean() * 252) / te if te > 0 else 0.0
            s["info_ratio"] = ir
        else:
            for k in ["ann_return","ann_vol","sharpe","sortino","calmar","max_dd","profit_factor","var_95","cvar_95","beta","alpha","treynor","info_ratio"]:
                s[k] = 0
        return s

    def chart_health_gauge(self, score):
        key = ("health_gauge", score)
        return self._chart_memo(key, lambda: self._chart_health_gauge_impl(score))
    def _chart_health_gauge_impl(self, score):
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor('#0a0a0a')
        ax.set_facecolor('#0a0a0a')
        theta = np.linspace(np.pi, 0, 100)
        for i, (lo, hi, col) in enumerate([(0, 35, '#ff3366'), (35, 50, '#ff9900'), (50, 75, '#ffd700'), (75, 100, '#00ff9d')]):
            t1 = np.pi - (lo / 100 * np.pi)
            t2 = np.pi - (hi / 100 * np.pi)
            seg = np.linspace(t1, t2, 30)
            ax.fill_between(np.cos(seg) * 1.0, np.sin(seg) * 0.8, np.sin(seg) * 1.0, color=col, alpha=0.3)
        needle_angle = np.pi - (score / 100 * np.pi)
        ax.plot([0, np.cos(needle_angle) * 0.85], [0, np.sin(needle_angle) * 0.85], color='#ffffff', linewidth=3, solid_capstyle='round')
        ax.plot(0, 0, 'o', color='#ffffff', markersize=6)
        grade = "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 50 else "D" if score >= 35 else "F"
        gc = '#00ff9d' if score >= 65 else '#ffd700' if score >= 50 else '#ff3366'
        ax.text(0, -0.25, f"{score}/100  ({grade})", ha='center', fontsize=18, fontweight='bold', color=gc)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.4, 1.15)
        ax.axis('off')
        return self._fig_to_base64(fig)

    def _daily_dollar_pnl(self):
        """Dollar profit/loss per day from the bookkeeping equity series
        (actual dollars earned that day — NOT past return × today's value)."""
        if not self.equity_series.empty and len(self.equity_series) >= 2:
            return self.equity_series.diff().dropna()
        return pd.Series(dtype=float)

    def chart_daily_profit(self, mode='$', start_idx=0, end_idx=None, cumulative=False, chart_style='bar', show_avg=False):
        key = ("daily_profit", mode, start_idx, end_idx, cumulative, chart_style, show_avg)
        return self._chart_memo(key, lambda: self._chart_daily_profit_impl(
            mode, start_idx, end_idx, cumulative, chart_style, show_avg))
    def _chart_daily_profit_impl(self, mode='$', start_idx=0, end_idx=None, cumulative=False, chart_style='bar', show_avg=False):
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#0a0a0a')
        ax.set_facecolor('#121212')
        if not self.returns_series.empty:
            if mode == '%':
                daily_pnl = self.returns_series * 100
                ylabel_fmt = lambda x, _: f"{x:.2f}%"
                title_suffix = "(%)"
            else:
                dollar = self._daily_dollar_pnl()
                if not dollar.empty and len(dollar) == len(self.returns_series):
                    daily_pnl = dollar
                else:
                    # Fallback approximation when no equity series exists
                    daily_pnl = self.returns_series * self.total_value if self.total_value > 0 else self.returns_series
                ylabel_fmt = lambda x, _: f"${x:,.0f}"
                title_suffix = "($)"
            if end_idx is None:
                end_idx = len(daily_pnl)
            daily_pnl = daily_pnl.iloc[start_idx:end_idx]
            if cumulative:
                # Dollars cumulate additively from the equity curve; percentages COMPOUND
                if mode == '%':
                    cum_pnl = ((1 + daily_pnl / 100).cumprod() - 1) * 100
                else:
                    cum_pnl = daily_pnl.cumsum()
                title_suffix = f"Cumulative {title_suffix}"
                if chart_style == 'line':
                    ax.plot(cum_pnl.index, cum_pnl.values, color="#00ff9d", linewidth=2)
                    ax.fill_between(cum_pnl.index, cum_pnl.values, alpha=0.1, color="#00ff9d")
                elif chart_style == 'area':
                    ax.fill_between(cum_pnl.index, 0, cum_pnl.values,
                                    where=(cum_pnl.values >= 0), alpha=0.4, color="#00ff9d")
                    ax.fill_between(cum_pnl.index, 0, cum_pnl.values,
                                    where=(cum_pnl.values < 0), alpha=0.4, color="#ff3366")
                    ax.plot(cum_pnl.index, cum_pnl.values, color="#ffffff", linewidth=1, alpha=0.5)
                else:
                    colors = ['#00ff9d' if v >= 0 else '#ff3366' for v in cum_pnl.values]
                    ax.bar(cum_pnl.index, cum_pnl.values, color=colors, alpha=0.7, width=1.0)
                ax.axhline(0, color='#555555', linewidth=0.5)
            else:
                if chart_style == 'line':
                    ax.plot(daily_pnl.index, daily_pnl.values, color="#00ff9d", linewidth=1.5, alpha=0.8)
                    ax.fill_between(daily_pnl.index, daily_pnl.values, 0,
                                    where=(daily_pnl.values >= 0), alpha=0.15, color="#00ff9d")
                    ax.fill_between(daily_pnl.index, daily_pnl.values, 0,
                                    where=(daily_pnl.values < 0), alpha=0.15, color="#ff3366")
                elif chart_style == 'area':
                    ax.fill_between(daily_pnl.index, 0, daily_pnl.values,
                                    where=(daily_pnl.values >= 0), alpha=0.5, color="#00ff9d")
                    ax.fill_between(daily_pnl.index, 0, daily_pnl.values,
                                    where=(daily_pnl.values < 0), alpha=0.5, color="#ff3366")
                else:
                    colors = ['#00ff9d' if v >= 0 else '#ff3366' for v in daily_pnl.values]
                    ax.bar(daily_pnl.index, daily_pnl.values, color=colors, alpha=0.7, width=1.0)
                ax.axhline(0, color='#555555', linewidth=0.5)
            if show_avg and len(daily_pnl) > 5:
                avg_val = daily_pnl.mean()
                ax.axhline(avg_val, color="#ffd700", linewidth=1, linestyle="--", alpha=0.7,
                           label=f"Avg: {avg_val:+.2f}")
                ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa", fontsize=8)
            import matplotlib.dates as mdates
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            fig.autofmt_xdate(rotation=45)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(ylabel_fmt))
        else:
            ax.text(0.5, 0.5, "Import data to see daily profit", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
            title_suffix = ""
        ax.set_title(f"DAILY PROFIT / LOSS {title_suffix}", color="#00ff9d", fontsize=14, fontweight="bold")
        ax.tick_params(colors='#aaaaaa')
        for spine in ax.spines.values(): spine.set_color('#333333')
        ax.grid(True, alpha=0.1, color='#555555')
        return self._fig_to_base64(fig)

    def chart_weekly_profit(self):
        return self._chart_memo("weekly_profit", self._chart_weekly_profit_impl)
    def _chart_weekly_profit_impl(self):
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#0a0a0a')
        ax.set_facecolor('#121212')
        if not self.equity_series.empty and len(self.equity_series) >= 5:
            # Actual dollars made each week from the equity curve
            weekly_eq = self.equity_series.resample('W').last().dropna()
            weekly_pnl = weekly_eq.diff().dropna()
        elif not self.returns_series.empty and len(self.returns_series) >= 5:
            weekly_pnl = self.compounded_weekly_returns() * self.total_value if self.total_value > 0 else self.compounded_weekly_returns()
        else:
            weekly_pnl = pd.Series(dtype=float)
        if not weekly_pnl.empty:
            colors = ['#00ff9d' if v >= 0 else '#ff3366' for v in weekly_pnl.values]
            ax.bar(range(len(weekly_pnl)), weekly_pnl.values, color=colors, alpha=0.8)
            ax.axhline(0, color='#555555', linewidth=0.5)
        else:
            ax.text(0.5, 0.5, "Import data to see weekly profit", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("WEEKLY PROFIT / LOSS", color="#ffd700", fontsize=14, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.tick_params(colors='#aaaaaa')
        for spine in ax.spines.values(): spine.set_color('#333333')
        ax.grid(True, alpha=0.1, color='#555555')
        return self._fig_to_base64(fig)

    def chart_rolling_weekly_profit(self):
        return self._chart_memo("rolling_weekly_profit", self._chart_rolling_weekly_profit_impl)
    def _chart_rolling_weekly_profit_impl(self):
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#0a0a0a')
        ax.set_facecolor('#121212')
        if not self.equity_series.empty and len(self.equity_series) >= 10:
            # Trailing 5-trading-day dollar change from the equity curve
            rolling_pnl = self.equity_series.diff(5).dropna()
        elif not self.returns_series.empty and len(self.returns_series) >= 10:
            rolling_w = (1 + self.returns_series).rolling(5).apply(lambda x: x.prod() - 1, raw=False)
            rolling_pnl = rolling_w * self.total_value if self.total_value > 0 else rolling_w
            rolling_pnl = rolling_pnl.dropna()
        else:
            rolling_pnl = pd.Series(dtype=float)
        if not rolling_pnl.empty:
            ax.plot(rolling_pnl.index, rolling_pnl.values, color='#00bfff', linewidth=1.5)
            ax.fill_between(rolling_pnl.index, rolling_pnl.values, 0, where=rolling_pnl.values >= 0, color='#00ff9d', alpha=0.3)
            ax.fill_between(rolling_pnl.index, rolling_pnl.values, 0, where=rolling_pnl.values < 0, color='#ff3366', alpha=0.3)
            ax.axhline(0, color='#555555', linewidth=0.5)
        else:
            ax.text(0.5, 0.5, "Import data to see rolling weekly profit", ha="center", va="center", color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("ROLLING 5-DAY (WEEKLY) PROFIT", color="#00bfff", fontsize=14, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.tick_params(colors='#aaaaaa')
        for spine in ax.spines.values(): spine.set_color('#333333')
        ax.grid(True, alpha=0.1, color='#555555')
        return self._fig_to_base64(fig)

    def holding_period_analysis(self):
        if self.master_df.empty or 'date' not in self.master_df.columns: return {}
        df = self.master_df.sort_values('date'); f = df['date'].min(); l = df['date'].max()
        d = (l-f).days if pd.notna(f) and pd.notna(l) else 0
        return {'first': str(f.date()) if pd.notna(f) else 'N/A', 'last': str(l.date()) if pd.notna(l) else 'N/A', 'days': d, 'years': round(d/365.25,1)}

    def trade_frequency_analysis(self):
        if self.master_df.empty or 'date' not in self.master_df.columns: return {}
        df = self.master_df.sort_values('date'); daily = df.groupby(df['date'].dt.date).size()
        return {'total': len(df), 'avg_daily': float(daily.mean()) if len(daily)>0 else 0, 'max_daily': int(daily.max()) if len(daily)>0 else 0}

    def day_of_week_returns(self):
        """Average annualized return by weekday, keyed by the ACTUAL day name
        (positional indexing mislabeled days when a weekday had no data)."""
        if self.returns_series.empty: return {}
        r = self.returns_series.dropna()
        by = r.groupby(r.index.dayofweek).mean() * 252
        names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        return {names[int(d)]: float(v) for d, v in by.items() if 0 <= int(d) <= 6}

    def monthly_seasonality(self):
        """Average compounded monthly return per calendar month."""
        if self.returns_series.empty: return {}
        m = self.compounded_monthly_returns()
        if m.empty: return {}
        by = m.groupby(m.index.month).mean()
        mo = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        return {mo[int(mm) - 1]: float(v) for mm, v in by.items() if 1 <= int(mm) <= 12}

    def best_worst_periods(self, period='M'):
        if self.returns_series.empty: return {'best':{},'worst':{}}
        if period == 'M':
            r = self.compounded_monthly_returns().dropna()
        else:
            r = (1 + self.returns_series).resample(period).prod() - 1
            r = r.dropna()
        if r.empty: return {'best':{},'worst':{}}
        return {'best': {'period': str(r.idxmax().date()), 'return': float(r.max())}, 'worst': {'period': str(r.idxmin().date()), 'return': float(r.min())}}

    # ====================== MONTE CARLO & SIMULATION METHODS ======================
    def monte_carlo_simulation(self, years=5, simulations=10000):
        """Run Monte Carlo simulation for portfolio returns.
        Drift and volatility come from the PORTFOLIO's own return series
        (the old version averaged per-asset means, ignoring weights)."""
        if not self.returns_series.empty and len(self.returns_series) >= 20:
            returns = self.returns_series
        elif not self.prices.empty:
            returns = self.prices.pct_change().dropna()
        else:
            return None
        mu = float(returns.mean())
        sigma = float(returns.std())
        dt = 1/252.0
        portfolio_value = self.total_value if self.total_value > 0 else 100000.0
        paths = np.zeros((252 * years, simulations))
        paths[0] = portfolio_value
        np.random.seed(42)
        for t in range(1, 252 * years):
            paths[t] = paths[t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.randn(simulations))
        return paths

    def monte_carlo_portfolio(self, n_sims=1000, horizon=252, initial=None):
        """Simulate portfolio value paths and return summary statistics."""
        if self.returns_series.empty:
            return {'median_final': 0}
        mu = float(self.returns_series.mean())
        sigma = float(self.returns_series.std())
        init = initial or max(self.total_value, 100000)
        np.random.seed(42)
        finals = []
        for _ in range(n_sims):
            rets = np.random.normal(mu, sigma, horizon)
            val = init * np.prod(1 + rets)
            finals.append(val)
        finals = sorted(finals)
        return {
            'initial': float(init),
            'median_final': float(np.median(finals)),
            'p5': float(np.percentile(finals, 5)),
            'p25': float(np.percentile(finals, 25)),
            'p75': float(np.percentile(finals, 75)),
            'p95': float(np.percentile(finals, 95)),
            'best': float(max(finals)),
            'worst': float(min(finals))
        }

    def monte_carlo_var(self, n_sims=10000, horizon=1, confidence=0.95):
        """Calculate Value at Risk using Monte Carlo simulation."""
        if self.returns_series.empty:
            return 0.0
        mu = float(self.returns_series.mean())
        sigma = float(self.returns_series.std())
        np.random.seed(42)
        sims = np.random.normal(mu * horizon, sigma * np.sqrt(horizon), n_sims)
        return float(-np.percentile(sims, (1 - confidence) * 100))

    def monte_carlo_cvar(self, n_sims=10000, horizon=1, confidence=0.95):
        """Calculate Conditional Value at Risk (Expected Shortfall) using Monte Carlo."""
        if self.returns_series.empty:
            return 0.0
        mu = float(self.returns_series.mean())
        sigma = float(self.returns_series.std())
        np.random.seed(42)
        sims = np.random.normal(mu * horizon, sigma * np.sqrt(horizon), n_sims)
        var = np.percentile(sims, (1 - confidence) * 100)
        return float(-np.mean(sims[sims <= var]))

    def chart_monte_carlo(self):
        return self._chart_memo("monte_carlo", self._chart_monte_carlo_impl)
    def _chart_monte_carlo_impl(self):
        """Generate Monte Carlo simulation paths chart."""
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_facecolor("#1a1a2e")
        paths = self.monte_carlo_simulation(years=5, simulations=200)
        if paths is not None:
            for i in range(min(200, paths.shape[1])):
                ax.plot(paths[:, i], alpha=0.05, color="#00ff9d", linewidth=0.5)
            ax.plot(np.median(paths, axis=1), color="#ffd700", linewidth=2, label="Median Path")
            ax.plot(np.percentile(paths, 95, axis=1), color="#00ff9d", linewidth=1, linestyle="--", label="95th Percentile")
            ax.plot(np.percentile(paths, 5, axis=1), color="#ff3366", linewidth=1, linestyle="--", label="5th Percentile")
            ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#aaaaaa")
        else:
            ax.text(0.5, 0.5, "Import data to run Monte Carlo simulation", ha="center", va="center",
                    color="#aaaaaa", fontsize=14, transform=ax.transAxes)
        ax.set_title("MONTE CARLO MULTIVERSE (200 paths)", color="#00ff9d", fontsize=14, fontweight="bold")
        ax.tick_params(colors="#aaaaaa")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        for spine in ax.spines.values():
            spine.set_color("#333333")
        return self._fig_to_base64(fig)

    def get_recommendations(self):
        """Generate portfolio recommendations based on current analysis."""
        if self.returns_series.empty or self.holdings.empty:
            return {"recommendations": [], "summary": "No data available for recommendations."}

        recs = []
        stats = self.portfolio_summary_stats()

        # Risk-based recommendations
        if stats.get('max_drawdown', 0) < -0.20:
            recs.append("Consider hedging strategies - portfolio has experienced significant drawdowns.")
        if stats.get('ann_volatility', 0) > 0.25:
            recs.append("High volatility detected - consider defensive positions or diversification.")

        # Return-based recommendations
        if stats.get('sharpe', 0) < 0.5:
            recs.append("Low risk-adjusted returns - review underperforming holdings.")
        if stats.get('ann_return', 0) < 0:
            recs.append("Negative annual returns - consider rebalancing strategy.")

        # Concentration check (weights come from market values, not share counts)
        hw = self.holdings_with_weights()
        if hw:
            max_weight = max(h['weight'] for h in hw)
            if max_weight > 25:
                recs.append(f"High concentration detected ({max_weight:.1f}% in single position) - consider diversification.")

        summary = f"Portfolio Health: {len(recs)} recommendations" if recs else "Portfolio appears well-balanced."
        return {"recommendations": recs, "summary": summary}

    def detect_patterns(self):
        """Detect common patterns in portfolio returns."""
        if self.returns_series.empty or len(self.returns_series) < 30:
            return {"patterns": [], "summary": "Insufficient data for pattern detection."}

        patterns = []
        rs = self.returns_series.dropna()

        # Momentum pattern
        recent_ret = rs.tail(20).mean()
        long_term_ret = rs.mean()
        if recent_ret > long_term_ret * 1.5:
            patterns.append("Positive momentum detected - recent returns above average.")
        elif recent_ret < long_term_ret * 0.5:
            patterns.append("Negative momentum detected - recent returns below average.")

        # Volatility pattern
        recent_vol = rs.tail(20).std()
        long_vol = rs.std()
        if recent_vol > long_vol * 1.5:
            patterns.append("Elevated volatility in recent period.")
        elif recent_vol < long_vol * 0.5:
            patterns.append("Low volatility period - potential calm before storm.")

        # Trend detection using simple regression
        if len(rs) >= 60:
            x = np.arange(len(rs))
            slope = np.polyfit(x, rs.values, 1)[0]
            if slope > 0.0001:
                patterns.append("Upward trend detected over analysis period.")
            elif slope < -0.0001:
                patterns.append("Downward trend detected - caution advised.")

        summary = f"Detected {len(patterns)} patterns" if patterns else "No significant patterns detected."
        return {"patterns": patterns, "summary": summary}

    def close(self):
        self.conn.close()

def _card(content, shadow="#00ff9d"):
    return ft.Card(
        content=ft.Container(
            content=content,
            padding=15,
            bgcolor="#121212",
            border_radius=16,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        ),
        elevation=8,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
    )

def _chart_image(b64_data):
    if not b64_data:
        return ft.Text("No chart data available. Import data first.", size=14, color="#aaaaaa")
    from flet.controls.box import BoxFit
    img = ft.Image(src=f"data:image/png;base64,{b64_data}", fit=BoxFit.CONTAIN)
    return img

def _chart_image_expandable(b64_data, page_ref=None, title="Chart"):
    """Chart image with expand-to-fullscreen button."""
    if not b64_data:
        return ft.Text("No chart data available. Import data first.", size=14, color="#aaaaaa")
    from flet.controls.box import BoxFit
    img_small = ft.Image(src=f"data:image/png;base64,{b64_data}", fit=BoxFit.CONTAIN)

    def open_fullscreen(e):
        if page_ref is None:
            return
        img_big = ft.Image(src=f"data:image/png;base64,{b64_data}", fit=BoxFit.CONTAIN, expand=True)
        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Text(title, size=20, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            content=ft.Container(content=img_big, width=900, height=600, bgcolor="#0a0a0a", border_radius=12, padding=10),
            actions=[ft.TextButton("CLOSE", on_click=lambda e2: close_dlg(e2))],
            actions_alignment=ft.MainAxisAlignment.END,
            bgcolor="#121212",
        )
        def close_dlg(e2):
            dlg.open = False
            page_ref.update()
        page_ref.overlay.append(dlg)
        dlg.open = True
        page_ref.update()

    expand_btn = ft.IconButton(icon=ft.Icons.FULLSCREEN, icon_color="#00ff9d", icon_size=20,
                                tooltip="Expand chart", on_click=open_fullscreen)
    return ft.Column([
        ft.Row([ft.Container(expand=True), expand_btn], spacing=0),
        img_small,
    ], spacing=0)

def main(page: ft.Page):
    # ====================== THEME ======================
    page.title = "ULTRA PORTFOLIO MANAGER V2.01"
    page.theme_mode = ft.ThemeMode.DARK
    page.theme = ft.Theme(
        color_scheme_seed="#00ff9d",
        font_family="Roboto",
        text_theme=ft.TextTheme(
            title_large=ft.TextStyle(size=52, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            body_large=ft.TextStyle(size=18, color="#ffffff"),
        ),
        visual_density=ft.VisualDensity.COMFORTABLE,
    )
    page.padding = 0
    page.bgcolor = "#0a0a0a"

    data = UltraDataEngine()

    # ====================== EXPANDABLE CHART (page-aware) ======================
    def _chart_img(b64_data, title="Chart"):
        """Page-aware chart image with fullscreen expand button."""
        if not b64_data:
            return ft.Text("No chart data available. Import data first.", size=14, color="#aaaaaa")
        from flet.controls.box import BoxFit
        img_small = ft.Image(src=f"data:image/png;base64,{b64_data}", fit=BoxFit.CONTAIN)
        def open_fullscreen(e):
            img_big = ft.Image(src=f"data:image/png;base64,{b64_data}", fit=BoxFit.CONTAIN, expand=True)
            def _close_dlg(e2):
                dlg.open = False
                page.update()
            # Use page dimensions to make truly fullscreen
            pw = page.width or 1200
            ph = page.height or 800
            dlg = ft.AlertDialog(
                modal=True,
                title=ft.Text(title, size=20, weight=ft.FontWeight.BOLD, color="#00ff9d"),
                content=ft.Container(
                    content=img_big,
                    width=pw - 60,
                    height=ph - 120,
                    bgcolor="#0a0a0a",
                    border_radius=12,
                    padding=10,
                    expand=True,
                ),
                actions=[ft.TextButton("CLOSE", on_click=_close_dlg)],
                actions_alignment=ft.MainAxisAlignment.END,
                bgcolor="#121212",
            )
            page.overlay.append(dlg)
            dlg.open = True
            page.update()
        expand_btn = ft.IconButton(icon=ft.Icons.FULLSCREEN, icon_color="#00ff9d", icon_size=18,
                                    tooltip="View full size", on_click=open_fullscreen)
        return ft.Column([
            ft.Row([ft.Container(expand=True), expand_btn], spacing=0),
            img_small,
        ], spacing=0)

    # Shadow the global _chart_image so ALL charts get fullscreen expand
    _chart_image = _chart_img

    # ====================== SNACKBAR HELPER ======================
    snack = ft.SnackBar(content=ft.Text(""), bgcolor="#121212")

    def show_snack(msg, color="#121212"):
        snack.content = ft.Text(msg, color="#ffffff")
        snack.bgcolor = color
        snack.open = True
        page.update()

    # ====================== LIVE TICKER ======================
    live_value = ft.Text(f"${int(data.total_value):,}", size=24, weight=ft.FontWeight.BOLD, color="#00ff9d")
    ticker_running = {"flag": False}

    def update_live_ticker():
        if ticker_running["flag"]:
            return
        ticker_running["flag"] = True
        last_val = None
        while True:
            try:
                cur = int(data.total_value)
                # Only push a page.update() when the displayed value actually
                # changed — a perpetual 5s redraw was a constant UI bottleneck.
                if cur != last_val:
                    live_value.value = f"${cur:,}"
                    live_value.color = "#00ff9d"
                    page.update()
                    last_val = cur
                time.sleep(5)
            except Exception:
                break
        ticker_running["flag"] = False

    # ====================== IMPORT (File Browser + manual path) ======================
    folder_field = ft.TextField(
        label="Path (folder or file)...", expand=True, border_color="#00ff9d",
        color="#ffffff", text_size=14, dense=True,
    )
    file_list_col = ft.Column(spacing=4, scroll=ft.ScrollMode.AUTO, height=200)
    file_checkboxes = {}  # {filepath: Checkbox}
    SUPPORTED_EXT = {'.csv', '.tsv', '.txt', '.xlsx', '.xls', '.json', '.parquet', '.feather', '.html', '.htm', '.xml', '.orc'}

    def scan_folder(e=None):
        """Scan the given folder (or app folder) for importable files."""
        raw = (folder_field.value or "").strip()
        search_dir = raw if raw and os.path.isdir(raw) else os.path.dirname(os.path.abspath(__file__))
        if not raw:
            folder_field.value = search_dir
        file_list_col.controls.clear()
        file_checkboxes.clear()
        found = []
        try:
            for root, _, files in os.walk(search_dir):
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    if ext in SUPPORTED_EXT:
                        fp = os.path.join(root, f)
                        found.append((f, fp, ext, os.path.getsize(fp)))
                # Only scan top-level, not deep subdirs
                break
        except Exception:
            pass
        if not found:
            file_list_col.controls.append(ft.Text("No importable files found in this folder.", color="#888888", size=12))
        else:
            sel_all_cb = ft.Checkbox(label=f"Select All ({len(found)} files)", value=False, fill_color="#00ff9d",
                                      check_color="#0a0a0a", label_text_style=ft.TextStyle(color="#ffd700", size=12))
            def toggle_all(e2):
                for cb in file_checkboxes.values():
                    cb.value = sel_all_cb.value
                page.update()
            sel_all_cb.on_change = toggle_all
            file_list_col.controls.append(sel_all_cb)
            for fname, fpath, ext, size in sorted(found, key=lambda x: x[0]):
                size_str = f"{size/1024:.0f} KB" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
                cb = ft.Checkbox(label=f"{fname}  ({ext}, {size_str})", value=False, fill_color="#00ff9d",
                                  check_color="#0a0a0a", label_text_style=ft.TextStyle(color="#ffffff", size=11))
                file_checkboxes[fpath] = cb
                file_list_col.controls.append(cb)
        page.update()

    import_status = ft.Row([
        ft.ProgressRing(width=20, height=20, stroke_width=2, color="#00ff9d", visible=False),
        ft.Text("", size=12, color="#00ff9d", italic=True),
    ], spacing=8, visible=False)

    # Main screen overlay for loading during imports
    main_loading_overlay = ft.Container(
        content=ft.Column([
            ft.ProgressRing(width=60, height=60, stroke_width=4, color="#00ff9d"),
            ft.Text("Importing data...", size=20, color="#00ff9d", weight=ft.FontWeight.BOLD),
            ft.Text("Please wait while files are processed", size=14, color="#888888"),
        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, alignment=ft.MainAxisAlignment.CENTER, spacing=16),
        bgcolor=ft.Colors.with_opacity(0.85, "#0a0a0a"),
        expand=True,
        visible=False,
        alignment=ft.Alignment(0, 0),
    )

    def do_import(e):
        # Collect checked files, or fall back to manual path
        selected = [fp for fp, cb in file_checkboxes.items() if cb.value]
        raw = (folder_field.value or "").strip()
        if not selected and not raw:
            show_snack("Select files or enter a folder path to import.", "#663300")
            return
        # Show loading indicator on import bar AND main screen overlay
        import_status.controls[0].visible = True
        import_status.controls[1].value = f"Importing {len(selected) if selected else 'all'} file(s)..."
        import_status.visible = True
        main_loading_overlay.visible = True
        page.update()
        def thread_func():
            try:
                if selected:
                    total = 0
                    for i, fp in enumerate(selected):
                        import_status.controls[1].value = f"Importing file {i+1}/{len(selected)}..."
                        page.update()
                        total += data._import_single_file(fp)
                    count = total
                else:
                    import_status.controls[1].value = "Scanning folder and importing..."
                    page.update()
                    count = data.import_multi(raw)
                import_status.controls[1].value = "Processing data..."
                page.update()
                if count > 0:
                    summary = data.get_import_summary()
                    files_n = len(summary)
                    fmts = set(s['format'] for s in summary)
                    import_status.controls[0].visible = False
                    import_status.controls[1].value = f"✓ Imported {count:,} records from {files_n} file(s)"
                    main_loading_overlay.visible = False
                    page.update()
                    ap, af, _askip = data.audit_summary()
                    if af > 0:
                        show_snack(f"Imported {count:,} records — MATH AUDIT: {af} CHECK(S) FAILED! See Math Audit tab.", "#663300")
                    else:
                        show_snack(f"Imported {count:,} records ({', '.join(fmts)}) — math verified: {ap} checks passed", "#006644")
                    load_category(nav_rail.selected_index)
                else:
                    import_status.controls[0].visible = False
                    import_status.controls[1].value = "No valid data found."
                    import_status.controls[1].color = "#ff3366"
                    main_loading_overlay.visible = False
                    page.update()
                    show_snack("No valid data found in selected files.", "#663300")
            except Exception as ex:
                import_status.controls[0].visible = False
                import_status.controls[1].value = f"Error: {ex}"
                import_status.controls[1].color = "#ff3366"
                main_loading_overlay.visible = False
                page.update()
                show_snack(f"Import error: {ex}", "#663300")
        threading.Thread(target=thread_func, daemon=True).start()

    # Auto-scan on startup
    try:
        scan_folder()
    except Exception:
        pass

    # ====================== APPBAR ======================
    header = ft.AppBar(
        title=ft.Row([
            ft.Icon(ft.Icons.TRENDING_UP, color="#ffd700", size=30),
            ft.Text("ULTRA PORTFOLIO", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            ft.Text(" V2.01", size=14, weight=ft.FontWeight.BOLD, color="#ffd700"),
        ], spacing=6),
        bgcolor="#121212",
        actions=[
            ft.Container(
                content=ft.Column([
                    ft.Text("LIVE VALUE", size=9, color="#aaaaaa"),
                    live_value,
                ], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.END),
                padding=ft.Padding(left=0, top=0, right=10, bottom=0),
            ),
        ],
        elevation=8,
    )

    # ====================== ABOUT PAGE (full) ======================
    def build_about_page():
        col = ft.Column(spacing=12, scroll=ft.ScrollMode.AUTO, expand=True)
        col.controls.append(ft.Text("ULTRA PORTFOLIO MANAGER", size=32, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text("Version 2.01 (Math-Verified, Performance-Tuned)", size=20, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text("A standalone single-file portfolio manager with bookkeeping-correct math", size=13, color="#888888", italic=True))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text(
            "A single-file Python portfolio management application built with Flet. "
            "Designed for investors who want a comprehensive view of their portfolio with "
            "bookkeeping-correct accounting, a multi-review Math Audit engine that proves "
            "the numbers reconcile on every update, and beautiful dark-themed visualizations. "
            "Features 100+ engine methods, 26 interactive tabs across 6 navigation categories, "
            "17 chart types, and full CAPM/risk-adjusted analytics.",
            size=14, color="#cccccc",
        ))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # STATS BANNER
        def _stat(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=20, weight=ft.FontWeight.BOLD, color=color)], spacing=2, horizontal_alignment=ft.CrossAxisAlignment.CENTER), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        col.controls.append(ft.Row([
            _stat("Engine Methods", "106", "#00ff9d"),
            _stat("Tabs", "26", "#ffd700"),
            _stat("Categories", "6", "#00bfff"),
            _stat("Chart Types", "17", "#ff9900"),
            _stat("Lines of Code", "5,500+", "#9966ff"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # TECHNOLOGY STACK
        col.controls.append(ft.Text("TECHNOLOGY STACK", size=18, weight=ft.FontWeight.BOLD, color="#ffd700"))
        tech = [
            ("Flet", "Cross-platform UI framework (desktop + web)"),
            ("DuckDB", "Embedded analytical SQL database for fast queries"),
            ("Pandas & NumPy", "Data manipulation, numerical computing, time-series"),
            ("yfinance", "Historical market data, dividends, benchmarks (cached)"),
            ("Matplotlib", "17 chart types rendered as embedded base64 images"),
            ("Decimal", "Exact arithmetic for the multi-review Math Audit engine"),
            ("Python 3.12", "Modern runtime with full wheel support"),
        ]
        for name, desc in tech:
            col.controls.append(ft.Row([
                ft.Text(f"{name}:", size=13, weight=ft.FontWeight.BOLD, color="#00ff9d", width=150),
                ft.Text(desc, size=12, color="#aaaaaa", expand=True),
            ]))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # FULL FEATURE INVENTORY
        col.controls.append(ft.Text("COMPLETE FEATURE INVENTORY", size=18, weight=ft.FontWeight.BOLD, color="#ffd700"))
        features = {
            "Dashboard (5 tabs)": "15 KPIs (value, G/L, return, vol, Sharpe, Sortino, profit factor, VaR, win rate, streaks, recovery), equity curve with toggles, Math Audit verification tab, summary stats, portfolio health score gauge, daily/weekly profit charts",
            "Progress (1 tab)": "Progression timeline with equity curve, drawdown, and rolling metrics",
            "Portfolio (4 tabs)": "Holdings table (qty/price/value/weight/cost/G-L/%), holdings bar chart, top gainers & losers, trade log with dates",
            "Analysis (9 tabs)": "Correlation matrix, market graphs, sector allocation pie, performance attribution, returns distribution histogram, monthly heatmap, benchmark comparison (SPY/QQQ/DIA/IWM), correlation deep-dive, risk-adjusted returns (CAPM alpha/beta/Treynor/info ratio)",
            "Risk (7 tabs)": "Risk radar chart, diversification score, market regime detection, drawdown chart, rolling Sharpe (60d), rolling volatility (30d), win/loss streaks & recovery time",
            "About (this page)": "Full feature inventory and technology stack",
        }
        for cat, desc in features.items():
            col.controls.append(ft.Text(cat, size=13, weight=ft.FontWeight.BOLD, color="#00ff9d"))
            col.controls.append(ft.Text(desc, size=12, color="#aaaaaa"))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # MATH AUDIT EXPLANATION
        col.controls.append(ft.Text("MATH AUDIT ENGINE", size=18, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text(
            "Every headline figure is re-derived through an INDEPENDENT arithmetic path "
            "(exact Decimal arithmetic or a different algorithm) and required to reconcile "
            "with the engine's pandas/float path. The audit runs automatically after every "
            "import; results appear in the Math Audit tab. A FAIL means the books do not "
            "add up. 15 checks cover: total value, market value identity, weights, G/L "
            "identities, portfolio identity, equity curve reconciliation, compounding "
            "proof, drawdown, annualization, VaR, win rate, profit factor, and monthly "
            "compounding.",
            size=12, color="#cccccc",
        ))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # COMPLETE ENGINE METHOD INVENTORY
        col.controls.append(ft.Text("COMPLETE ENGINE METHOD INVENTORY (106 methods)", size=18, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text("Every method in the UltraDataEngine, organized by category:", size=12, color="#aaaaaa"))
        engine_categories = {
            "Core & Import (9)": [
                "__init__", "_init_db", "_persist_records", "_read_file_to_df",
                "_import_single_file", "import_folder", "import_multi",
                "get_import_summary", "_load_open_positions",
            ],
            "Bookkeeping & Valuation (8)": [
                "_compute_holdings_and_prices", "_build_equity_series",
                "_generate_returns_series", "_derive_row_cost_basis",
                "_clean_numeric", "holdings_with_weights", "get_asset_source_map",
                "_update_import_summary",
            ],
            "Math Audit (3)": [
                "run_math_audit", "audit_summary", "_dec",
            ],
            "Memoization (2)": [
                "_memo", "_chart_memo",
            ],
            "Portfolio Analytics & KPIs (12)": [
                "portfolio_summary_stats", "win_loss_streaks", "recovery_time",
                "profit_factor", "risk_adjusted_returns", "correlation_matrix",
                "performance_attribution", "portfolio_health_score",
                "holding_period_analysis", "trade_frequency_analysis",
                "top_gainers", "top_losers",
            ],
            "Risk Metrics (8)": [
                "max_drawdown", "value_at_risk", "conditional_var",
                "beta_vs_market", "rolling_sharpe", "rolling_volatility",
                "drawdown_series", "_spy_returns",
            ],
            "Returns & Seasonality (7)": [
                "compounded_monthly_returns", "compounded_weekly_returns",
                "day_of_week_returns", "monthly_seasonality",
                "best_worst_periods", "_daily_dollar_pnl", "filter_by_timerange",
            ],
            "Monte Carlo (4)": [
                "monte_carlo_simulation", "monte_carlo_portfolio",
                "monte_carlo_var", "monte_carlo_cvar",
            ],
            "Chart Generators (17 types)": [
                "chart_equity_curve", "chart_correlation_matrix", "chart_candlestick",
                "chart_benchmark_overlay", "chart_drawdown", "chart_holdings_bar",
                "chart_returns_histogram", "chart_sector_pie", "chart_rolling_sharpe",
                "chart_rolling_volatility", "chart_monthly_heatmap", "chart_health_gauge",
                "chart_daily_profit", "chart_weekly_profit", "chart_rolling_weekly_profit",
                "chart_risk_radar", "chart_monte_carlo",
            ],
            "Inspection & Reports (8)": [
                "get_trade_log", "get_recommendations", "get_time_hierarchy",
                "sector_breakdown", "generate_diversification_score",
                "detect_market_regime", "detect_patterns", "benchmark_comparison",
            ],
            "Correlation & Deep Dive (2)": [
                "correlation_deep_dive", "correlation_matrix",
            ],
            "Infrastructure (3)": [
                "_fig_to_base64", "close",
            ],
        }
        total_listed = 0
        for cat_name, methods in engine_categories.items():
            total_listed += len(methods)
            method_list = ", ".join(methods)
            col.controls.append(ft.Container(
                content=ft.Column([
                    ft.Text(f"{cat_name}", size=13, weight=ft.FontWeight.BOLD, color="#00ff9d"),
                    ft.Text(method_list, size=11, color="#aaaaaa"),
                ], spacing=2),
                bgcolor="#0f0f0f",
                padding=ft.Padding(left=10, top=6, right=10, bottom=6),
                border_radius=8,
            ))
        col.controls.append(ft.Text(f"Total: {total_listed} engine methods (including private helpers)", size=14, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # DATA IMPORT
        col.controls.append(ft.Text("DATA IMPORT", size=18, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text(
            "Supports CSV, TSV, Excel (.xlsx/.xls), JSON, Parquet, Feather, and HTML table files. "
            "Paste a folder path in the import bar on the Dashboard page and click IMPORT. "
            "The engine auto-detects date, symbol, quantity, and price columns. "
            "Fidelity-style positions files (date only in filename) import via filename-date inference. "
            "All values default to N/A or 0 when no data is loaded — the app never crashes on empty data.",
            size=12, color="#cccccc",
        ))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # CREDITS
        col.controls.append(ft.Text("CREDITS", size=18, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text("Developed with AI assistance (Devin / Cascade)", size=13, color="#aaaaaa"))
        col.controls.append(ft.Text("Open-source libraries: Flet, DuckDB, Pandas, NumPy, yfinance, Matplotlib", size=12, color="#666666"))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text(
            "Built with care. 106 engine methods. 26 tabs across 6 categories. 17 chart types. "
            "Bookkeeping-correct math with multi-review verification. "
            "All data defaults to N/A when not loaded. Zero crashes on empty portfolios.",
            size=13, color="#888888", italic=True,
        ))
        return ft.Container(content=col, padding=20, bgcolor="#121212", border_radius=16)

    # ====================== TAB BUILDERS ======================
    def dashboard_tab():
        s = data.portfolio_summary_stats()
        pf = data.profit_factor()
        wl = data.win_loss_streaks()
        rec = data.recovery_time()
        ra = data.risk_adjusted_returns()
        hs = data.portfolio_health_score()
        hp = data.holding_period_analysis()
        tf = data.trade_frequency_analysis()

        vol = s.get("ann_volatility", 0)
        sharpe = s.get("sharpe", 0)
        sortino = s.get("sortino", 0)
        calmar = s.get("calmar", 0)
        max_dd = s.get("max_drawdown", 0)
        total_gl = s.get("total_gain_loss", 0)
        gl_color = "#00ff9d" if total_gl >= 0 else "#ff3366"
        n_hold = s.get("num_holdings", 0)
        ann_ret = s.get("ann_return", 0)
        best = s.get("best_day", 0)
        worst = s.get("worst_day", 0)
        win_rate = s.get("win_rate", 0)
        var95 = s.get("var_95", 0)
        cvar95 = s.get("cvar_95", 0)
        gl_pct = s.get("total_gain_pct", 0)
        skew = s.get("skewness", 0)
        kurt = s.get("kurtosis", 0)
        pos_days = s.get("positive_days", 0)
        neg_days = s.get("negative_days", 0)
        beta = ra.get("beta", 0)
        alpha = ra.get("alpha", 0)
        treynor = ra.get("treynor", 0)
        info_ratio = ra.get("info_ratio", 0)
        total_cb = s.get("total_cost_basis", 0)
        journey_days = hp.get('days', 0)
        journey_years = hp.get('years', 0)
        total_trades = tf.get('total', 0)
        grade = hs.get('grade', 'N/A')
        health_score = hs.get('score', 0)

        def _dk(label, val, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(val), size=18, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=12, expand=True)
        def _dk_sm(label, val, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(str(val), size=15, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=8, border_radius=10, expand=True)
        def _fv(v, fmt=".2f"):
            if v == 0: return "N/A"
            return f"{v:{fmt}}"

        # Row 1: Portfolio value overview
        kpi_row1 = ft.Row([
            _dk("Total Value", f"${data.total_value:,.0f}", "#ffd700"),
            _dk("Cost Basis", f"${total_cb:,.0f}" if total_cb else "N/A", "#aaaaaa"),
            _dk("Total G/L", f"${total_gl:,.0f}" if total_gl != 0 else "N/A", gl_color),
            _dk("G/L %", f"{gl_pct:+.1f}%" if gl_pct != 0 else "N/A", gl_color),
            _dk("Ann. Return", f"{ann_ret:.1%}" if ann_ret != 0 else "N/A", "#00ff9d" if ann_ret >= 0 else "#ff3366"),
        ], spacing=6)
        # Row 2: Risk metrics
        kpi_row2 = ft.Row([
            _dk("Volatility", f"{vol:.1%}" if vol != 0 else "N/A", "#ff3366"),
            _dk("Sharpe", _fv(sharpe), "#00ff9d" if sharpe > 0 else "#ff3366"),
            _dk("Sortino", _fv(sortino), "#00ff9d" if sortino > 0 else "#ff3366"),
            _dk("Calmar", _fv(calmar), "#00ff9d" if calmar > 0 else "#ff3366"),
            _dk("Max DD", f"{max_dd:.1%}" if max_dd != 0 else "N/A", "#ff3366"),
        ], spacing=6)
        # Row 3: Trading stats
        kpi_row3 = ft.Row([
            _dk("Profit Factor", f"{pf:.2f}" if pf != 0 else "N/A", "#00ff9d" if pf > 1 else "#ff3366"),
            _dk("Win Rate", f"{win_rate:.0%}" if win_rate != 0 else "N/A", "#00ff9d" if win_rate > 0.5 else "#ff3366"),
            _dk("Best Day", f"{best:.2%}" if best != 0 else "N/A", "#00ff9d"),
            _dk("Worst Day", f"{worst:.2%}" if worst != 0 else "N/A", "#ff3366"),
            _dk("Win Streak", f"{wl['longest_win']}d" if wl['longest_win'] > 0 else "N/A", "#00ff9d"),
        ], spacing=6)
        # Row 4: Risk deep dive
        kpi_row4 = ft.Row([
            _dk("VaR 95%", f"{var95:.2%}" if var95 != 0 else "N/A", "#ff3366"),
            _dk("CVaR 95%", f"{cvar95:.2%}" if cvar95 != 0 else "N/A", "#ff3366"),
            _dk("Beta (SPY)", _fv(beta), "#ffd700"),
            _dk("Alpha (CAPM)", f"{alpha:.2%}" if alpha != 0 else "N/A", "#00ff9d" if alpha > 0 else "#ff3366"),
            _dk("Treynor", _fv(treynor), "#00ff9d" if treynor > 0 else "#ff3366"),
        ], spacing=6)
        # Row 5: Distribution & Advanced
        kpi_row5 = ft.Row([
            _dk_sm("Skewness", _fv(skew, ".3f"), "#00ff9d" if skew > 0 else "#ff3366"),
            _dk_sm("Kurtosis", _fv(kurt, ".3f"), "#ffd700"),
            _dk_sm("Positive Days", str(pos_days) if pos_days else "N/A", "#00ff9d"),
            _dk_sm("Negative Days", str(neg_days) if neg_days else "N/A", "#ff3366"),
            _dk_sm("Info Ratio", _fv(info_ratio), "#00ff9d" if info_ratio > 0 else "#ff3366"),
            _dk_sm("Loss Streak", f"{wl['longest_loss']}d" if wl['longest_loss'] > 0 else "N/A", "#ff3366"),
        ], spacing=4)
        # Row 6: Portfolio overview
        kpi_row6 = ft.Row([
            _dk_sm("Holdings", str(n_hold) if n_hold > 0 else "0", "#ffd700"),
            _dk_sm("Total Trades", f"{total_trades:,}" if total_trades else "N/A", "#9966ff"),
            _dk_sm("Journey", f"{journey_years}yr ({journey_days:,}d)" if journey_days else "N/A", "#00bfff"),
            _dk_sm("Health Grade", grade, "#00ff9d" if health_score >= 65 else "#ffd700" if health_score >= 50 else "#ff3366"),
            _dk_sm("Health Score", f"{health_score}/100", "#00ff9d" if health_score >= 65 else "#ffd700" if health_score >= 50 else "#ff3366"),
            _dk_sm("Current Streak", f"{wl['current_streak']}d ({wl['current_type']})" if wl['current_type'] != 'N/A' else "N/A", "#00ff9d" if wl.get('current_type') == 'win' else "#ff3366"),
        ], spacing=4)

        # Recovery & drawdown status
        rec_parts = []
        if rec['max_recovery_days'] > 0:
            rec_parts.append(f"Max recovery: {rec['max_recovery_days']}d")
        if rec.get('avg_recovery_days', 0) > 0:
            rec_parts.append(f"Avg recovery: {rec['avg_recovery_days']:.0f}d")
        if rec['currently_in_drawdown']:
            rec_parts.append(f"IN DRAWDOWN: {rec['current_dd_days']}d")
        rec_text = "  |  ".join(rec_parts) if rec_parts else "No drawdown recovery data"

        # --- Equity curve with toggles ---
        eq_state = {'sma20': False, 'sma50': True, 'sma200': False, 'bb': False, 'log': False, 'dd': False, 'pct': False}
        eq_chart = ft.Container(content=_chart_image(data.chart_equity_curve(**{
            'show_sma20': eq_state['sma20'], 'show_sma50': eq_state['sma50'], 'show_sma200': eq_state['sma200'],
            'show_bollinger': eq_state['bb'], 'log_scale': eq_state['log'],
            'show_drawdown_shade': eq_state['dd'], 'show_pct': eq_state['pct']})))
        def _eq_refresh():
            eq_chart.content = _chart_image(data.chart_equity_curve(
                show_sma20=eq_state['sma20'], show_sma50=eq_state['sma50'], show_sma200=eq_state['sma200'],
                show_bollinger=eq_state['bb'], log_scale=eq_state['log'],
                show_drawdown_shade=eq_state['dd'], show_pct=eq_state['pct']))
            page.update()
        def _eq_tog(key):
            def handler(e):
                eq_state[key] = e.control.value
                _eq_refresh()
            return handler
        def _sw(label, key, val=False):
            return ft.Switch(label=label, value=val, active_color="#00ff9d", label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_eq_tog(key))
        eq_toggles = ft.Row([
            _sw("20d SMA", "sma20"), _sw("50d SMA", "sma50", True), _sw("200d SMA", "sma200"),
            _sw("Bollinger", "bb"), _sw("Log Scale", "log"), _sw("DD Shade", "dd"), _sw("% View", "pct"),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)
        col = ft.Column([
            ft.Text("DASHBOARD", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            ft.Text(f"Last updated: {datetime.now().strftime('%B %d, %Y %I:%M %p')}", size=11, color="#666666"),
            ft.Text("PORTFOLIO VALUE", size=13, weight=ft.FontWeight.BOLD, color="#ffd700"),
            kpi_row1,
            ft.Text("RISK METRICS", size=13, weight=ft.FontWeight.BOLD, color="#ff3366"),
            kpi_row2,
            ft.Text("TRADING PERFORMANCE", size=13, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            kpi_row3,
            ft.Text("RISK DEEP DIVE", size=13, weight=ft.FontWeight.BOLD, color="#ff9900"),
            kpi_row4,
            ft.Text("DISTRIBUTION & ADVANCED", size=13, weight=ft.FontWeight.BOLD, color="#9966ff"),
            kpi_row5,
            ft.Text("PORTFOLIO OVERVIEW", size=13, weight=ft.FontWeight.BOLD, color="#00bfff"),
            kpi_row6,
            ft.Divider(height=1, color="#333333"),
            ft.Text(rec_text, size=11, color="#888888", italic=True),
            ft.Divider(height=1, color="#333333"),
            ft.Text("EQUITY CURVE", size=15, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            eq_toggles,
            eq_chart,
        ], scroll=ft.ScrollMode.AUTO, spacing=8)

        return _card(col)


    def math_audit_tab():
        """Multi-review math verification results (auto-run on every import)."""
        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)

        def _rebuild():
            col.controls.clear()
            p, f, s = data.audit_summary()
            total = p + f + s
            if f > 0:
                banner_color = "#ff3366"
                banner = f"MATH AUDIT: {f} FAILED / {p} passed / {s} skipped — THE BOOKS DO NOT ADD UP"
            elif total == 0:
                banner_color = "#888888"
                banner = "MATH AUDIT: not run yet — import data or click RE-RUN AUDIT"
            else:
                banner_color = "#00ff9d"
                banner = f"MATH AUDIT: ALL {p} CHECKS PASSED ({s} skipped) — books reconciled"
            col.controls.append(ft.Container(
                content=ft.Text(banner, size=16, weight=ft.FontWeight.BOLD, color=banner_color),
                bgcolor="#1a1a2e", padding=12, border_radius=10,
            ))
            col.controls.append(ft.Text(
                "Every figure is re-derived through a second, independent arithmetic path "
                "(exact Decimal arithmetic or a different algorithm) and must reconcile with "
                "the engine's values. This runs automatically after every data update.",
                size=11, color="#888888", italic=True))
            col.controls.append(ft.Divider(height=1, color="#333333"))
            for c in data.math_audit:
                if c['status'] == 'PASS':
                    icon = ft.Icon(ft.Icons.CHECK_CIRCLE, color="#00ff9d", size=18)
                    name_color = "#cccccc"
                elif c['status'] == 'FAIL':
                    icon = ft.Icon(ft.Icons.CANCEL, color="#ff3366", size=18)
                    name_color = "#ff6666"
                else:
                    icon = ft.Icon(ft.Icons.INFO_OUTLINE, color="#888888", size=18)
                    name_color = "#888888"
                col.controls.append(ft.Container(
                    content=ft.Row([
                        icon,
                        ft.Column([
                            ft.Text(f"{c['name']}  [{c['status']}]", size=13,
                                    weight=ft.FontWeight.BOLD, color=name_color),
                            ft.Text(c['detail'], size=11, color="#999999"),
                        ], spacing=2),
                    ], spacing=8, vertical_alignment=ft.CrossAxisAlignment.START),
                    bgcolor="#121212", padding=8, border_radius=8,
                ))
            page.update()

        def _rerun(e):
            data.run_math_audit()
            _rebuild()

        col.controls.append(ft.Row([
            ft.Button("RE-RUN AUDIT", bgcolor="#00ff9d", color="#0a0a0a",
                      style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                      on_click=_rerun),
        ]))
        p, f, s = data.audit_summary()
        total = p + f + s
        if total == 0:
            col.controls.append(ft.Text("No audit results yet — import data or click RE-RUN AUDIT.",
                                       size=14, color="#aaaaaa"))
        _rebuild()
        return _card(col)

    def portfolio_tab():
        holdings_data = data.holdings_with_weights()
        def _pk(label, val, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(str(val), size=15, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=8, border_radius=10, expand=True)
        if not holdings_data:
            content = ft.Text("No holdings loaded. Import data first.", size=20, color="#aaaaaa")
        else:
            rows = []
            for h in holdings_data:
                # Unknown-basis holdings show N/A for cost/G/L rather than fabricated $0
                if h.get('basis_known', False):
                    gl_color = "#00ff9d" if h['gain_loss'] >= 0 else "#ff3366"
                    cb_txt = f"${h['cost_basis']:,.0f}"
                    gl_txt = f"${h['gain_loss']:,.0f}"
                    glp_txt = f"{h['gain_loss_pct']:+.1f}%"
                else:
                    gl_color = "#888888"
                    cb_txt = "N/A"
                    gl_txt = "N/A"
                    glp_txt = "N/A"
                rows.append(ft.DataRow(cells=[
                    ft.DataCell(ft.Text(h["symbol"], color="#ffffff", weight=ft.FontWeight.BOLD)),
                    ft.DataCell(ft.Text(f"{h['quantity']:.2f}", color="#ffffff")),
                    ft.DataCell(ft.Text(f"${h['price']:,.2f}", color="#ffd700")),
                    ft.DataCell(ft.Text(f"${h['market_value']:,.0f}", color="#00ff9d")),
                    ft.DataCell(ft.Text(f"{h['weight']:.1f}%", color="#ffffff")),
                    ft.DataCell(ft.Text(cb_txt, color="#aaaaaa")),
                    ft.DataCell(ft.Text(gl_txt, color=gl_color)),
                    ft.DataCell(ft.Text(glp_txt, color=gl_color)),
                ]))
            content = ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("Symbol", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Qty", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Price", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Value", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Weight", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Cost Basis", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Gain/Loss", color="#00ff9d")),
                    ft.DataColumn(ft.Text("G/L %", color="#00ff9d")),
                ],
                rows=rows,
                heading_row_color="#1a1a2e",
            )
        # Totals only include holdings with known cost basis (bookkeeping truth)
        known = [h for h in holdings_data if h.get('basis_known', False)] if holdings_data else []
        total_gl = sum(h['gain_loss'] for h in known)
        total_val = data.total_value
        total_cb = sum(h['cost_basis'] for h in known)
        gl_color = "#00ff9d" if total_gl >= 0 else "#ff3366"
        n = len(holdings_data)
        n_known = len(known)
        n_unknown = n - n_known
        # Concentration metrics
        weights = [h['weight'] / 100.0 for h in holdings_data] if holdings_data else []
        hhi = sum(w ** 2 for w in weights) * 10000 if weights else 0
        eff_n = 1.0 / sum(w ** 2 for w in weights) if weights and sum(w ** 2 for w in weights) > 0 else 0
        top5_wt = sum(sorted(weights, reverse=True)[:5]) * 100 if weights else 0
        max_wt = max(weights) * 100 if weights else 0
        # Winners/losers only count holdings with known G/L (unknown basis = neither)
        winners = sum(1 for h in known if h['gain_loss'] >= 0)
        losers = sum(1 for h in known if h['gain_loss'] < 0)
        avg_gl_pct = np.mean([h['gain_loss_pct'] for h in known]) if known else 0
        median_gl_pct = np.median([h['gain_loss_pct'] for h in known]) if known else 0
        best_h = max(known, key=lambda h: h['gain_loss_pct']) if known else None
        worst_h = min(known, key=lambda h: h['gain_loss_pct']) if known else None
        biggest_h = max(holdings_data, key=lambda h: h['market_value']) if holdings_data else None

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("PORTFOLIO HOLDINGS", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        # Summary KPIs
        col.controls.append(ft.Row([
            _pk("Total Value", f"${total_val:,.0f}", "#ffd700"),
            _pk("Cost Basis", f"${total_cb:,.0f}" if total_cb else "N/A", "#aaaaaa"),
            _pk("Total G/L", f"${total_gl:,.0f}" if total_gl != 0 else "N/A", gl_color),
            _pk("G/L %", f"{(total_gl/total_cb*100):+.1f}%" if total_cb else "N/A", gl_color),
            _pk("Holdings", str(n), "#ffffff"),
        ], spacing=4))
        col.controls.append(ft.Row([
            _pk("Winners", str(winners), "#00ff9d"),
            _pk("Losers", str(losers), "#ff3366"),
            _pk("Unknown Basis", str(n_unknown), "#888888" if n_unknown else "#666666"),
            _pk("Avg G/L %", f"{avg_gl_pct:+.1f}%", "#00ff9d" if avg_gl_pct >= 0 else "#ff3366"),
            _pk("Median G/L %", f"{median_gl_pct:+.1f}%", "#00ff9d" if median_gl_pct >= 0 else "#ff3366"),
            _pk("Win Ratio", f"{winners/max(1,winners+losers):.0%}" if (winners+losers) > 0 else "N/A", "#00ff9d" if winners > losers else "#ff3366"),
        ], spacing=4))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("CONCENTRATION ANALYSIS", size=15, weight=ft.FontWeight.BOLD, color="#ff9900"))
        col.controls.append(ft.Row([
            _pk("HHI Index", f"{hhi:.0f}", "#ff9900" if hhi > 2500 else "#ffd700" if hhi > 1500 else "#00ff9d"),
            _pk("Effective # Bets", f"{eff_n:.1f}", "#00ff9d" if eff_n > 5 else "#ffd700"),
            _pk("Top 5 Weight", f"{top5_wt:.1f}%", "#ff9900" if top5_wt > 80 else "#ffd700"),
            _pk("Max Position", f"{max_wt:.1f}%", "#ff3366" if max_wt > 30 else "#ffd700"),
            _pk("Largest", biggest_h['symbol'] if biggest_h else "N/A", "#ffd700"),
        ], spacing=4))
        col.controls.append(ft.Text("HHI < 1500 = diversified  |  1500-2500 = moderate  |  > 2500 = concentrated", size=10, color="#666666", italic=True))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # Best/Worst performers
        if best_h and worst_h:
            col.controls.append(ft.Text("TOP & BOTTOM PERFORMERS", size=15, weight=ft.FontWeight.BOLD, color="#ffd700"))
            col.controls.append(ft.Row([
                _pk(f"Best: {best_h['symbol']}", f"{best_h['gain_loss_pct']:+.1f}% (${best_h['gain_loss']:,.0f})", "#00ff9d"),
                _pk(f"Worst: {worst_h['symbol']}", f"{worst_h['gain_loss_pct']:+.1f}% (${worst_h['gain_loss']:,.0f})", "#ff3366"),
            ], spacing=4))
            col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(content)
        # Data provenance: which files each symbol came from
        source_map = data.get_asset_source_map()
        if source_map:
            col.controls.append(ft.Divider(height=1, color="#333333"))
            col.controls.append(ft.Text("DATA SOURCES", size=15, weight=ft.FontWeight.BOLD, color="#00bfff"))
            for sym, files in sorted(source_map.items()):
                col.controls.append(ft.Row([
                    ft.Text(sym, size=11, color="#ffffff", width=80, weight=ft.FontWeight.BOLD),
                    ft.Text(", ".join(files), size=10, color="#888888", expand=True),
                ], spacing=8))
        return _card(col)

    def analysis_tab():
        corr_container = ft.Container(
            content=ft.Text("Click 'Compute' to generate correlation matrix", size=14, color="#aaaaaa"),
            padding=10,
        )
        def _compute(e):
            corr_container.content = ft.Column([
                ft.ProgressRing(width=30, height=30, stroke_width=3, color="#00ff9d"),
                ft.Text("Computing correlation matrix...", size=12, color="#888888"),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER)
            page.update()
            try:
                corr_container.content = _chart_image(data.chart_correlation_matrix())
            except Exception as ex:
                corr_container.content = ft.Text(f"Error: {ex}", size=14, color="#ff3366")
            page.update()
        return _card(ft.Column([
            ft.Text("ADVANCED ANALYSIS", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            ft.Button("COMPUTE", bgcolor="#00ff9d", color="#0a0a0a",
                       style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                       on_click=_compute),
            corr_container,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))

    def market_graphs_tab():
        mg_opts = {'period': 120, 'sma20': False, 'sma50': False, 'volume': False, 'type': 'candle', 'timerange': 'ALL'}
        mg_chart_c = ft.Container(content=_chart_image(data.chart_candlestick()))
        def _mg_refresh():
            mg_chart_c.content = _chart_image(data.chart_candlestick(
                period=mg_opts['period'], show_sma20=mg_opts['sma20'], show_sma50=mg_opts['sma50'],
                show_volume=mg_opts['volume'], chart_type=mg_opts['type']))
            page.update()
        def _mg_tog(key):
            def handler(e):
                mg_opts[key] = e.control.value
                _mg_refresh()
            return handler
        def _mg_period(e):
            try: mg_opts['period'] = int(e.control.value)
            except: mg_opts['period'] = 120
            _mg_refresh()
        def _mg_type(e):
            mg_opts['type'] = e.control.value
            _mg_refresh()
        def _mg_timerange(e):
            mg_opts['timerange'] = e.control.value
            _mg_refresh()
        mg_toggles = ft.Row([
            ft.Text("Period:", size=11, color="#aaaaaa"),
            ft.Dropdown(value="120", width=90, options=[
                ft.dropdown.Option("30", "30d"), ft.dropdown.Option("60", "60d"),
                ft.dropdown.Option("120", "120d"), ft.dropdown.Option("252", "1yr"),
            ], on_select=_mg_period, border_color="#00ff9d", color="#ffffff", bgcolor="#1a1a2e"),
            ft.Text("Style:", size=11, color="#aaaaaa"),
            ft.Dropdown(value="candle", width=100, options=[
                ft.dropdown.Option("candle", "Candle"), ft.dropdown.Option("line", "Line"),
                ft.dropdown.Option("area", "Area"),
            ], on_select=_mg_type, border_color="#00ff9d", color="#ffffff", bgcolor="#1a1a2e"),
            ft.Text("Range:", size=11, color="#aaaaaa"),
            ft.Dropdown(value="ALL", width=90, options=[
                ft.dropdown.Option("1M", "1M"), ft.dropdown.Option("3M", "3M"),
                ft.dropdown.Option("6M", "6M"), ft.dropdown.Option("1Y", "1Y"),
                ft.dropdown.Option("ALL", "All"),
            ], on_select=_mg_timerange, border_color="#00ff9d", color="#ffffff", bgcolor="#1a1a2e"),
            ft.Switch(label="20d SMA", value=False, active_color="#00bfff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_mg_tog('sma20')),
            ft.Switch(label="50d SMA", value=False, active_color="#ffd700",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_mg_tog('sma50')),
            ft.Switch(label="Volume", value=False, active_color="#ff9900",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_mg_tog('volume')),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)
        # Filtered returns summary using filter_by_timerange
        filtered_rs = data.filter_by_timerange(data.returns_series, mg_opts['timerange'])
        filtered_label = f"Filtered returns: {len(filtered_rs)} days" if filtered_rs is not None and not filtered_rs.empty else "No returns in range"
        return _card(ft.Column([
            ft.Text("LIVE MARKET GRAPHS", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            mg_toggles,
            ft.Text(filtered_label, size=11, color="#888888", italic=True),
            mg_chart_c,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))


    def risk_radar_tab():
        s = data.portfolio_summary_stats()
        ra = data.risk_adjusted_returns()
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        radar_container = ft.Container(
            content=ft.Text("Click 'Compute' to generate risk radar", size=14, color="#aaaaaa"),
            padding=10,
        )
        def _compute(e):
            radar_container.content = ft.Column([
                ft.ProgressRing(width=30, height=30, stroke_width=3, color="#00ff9d"),
                ft.Text("Computing risk radar...", size=12, color="#888888"),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER)
            page.update()
            try:
                radar_container.content = _chart_image(data.chart_risk_radar())
            except Exception as ex:
                radar_container.content = ft.Text(f"Error: {ex}", size=14, color="#ff3366")
            page.update()

        # Compute advanced risk metrics inline
        vol = s.get("ann_volatility", 0)
        max_dd = s.get("max_drawdown", 0)
        var95 = s.get("var_95", 0)
        cvar95 = s.get("cvar_95", 0)
        sharpe = s.get("sharpe", 0)
        sortino = s.get("sortino", 0)
        calmar = s.get("calmar", 0)
        beta = ra.get("beta", 0)
        alpha = ra.get("alpha", 0)
        # Tail risk
        tail_ratio_val = 0
        if not rs.empty and len(rs) > 10:
            p95 = float(np.percentile(rs, 95))
            p5 = float(np.percentile(rs, 5))
            tail_ratio_val = abs(p95 / p5) if p5 != 0 else 0
        # Downside deviation
        downside_dev = float(rs[rs < 0].std() * np.sqrt(252)) if not rs.empty and (rs < 0).any() else 0

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("HOLOGRAPHIC RISK RADAR", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text("Multi-dimensional risk assessment across all portfolio dimensions", size=12, color="#aaaaaa"))
        col.controls.append(ft.Text("RISK OVERVIEW", size=15, weight=ft.FontWeight.BOLD, color="#ff3366"))
        col.controls.append(ft.Row([
            _kpi("Volatility", f"{vol:.1%}" if vol else "N/A", "#ff3366"),
            _kpi("Max Drawdown", f"{max_dd:.1%}" if max_dd else "N/A", "#ff3366"),
            _kpi("VaR 95%", f"{var95:.2%}" if var95 else "N/A", "#ff3366"),
            _kpi("CVaR 95%", f"{cvar95:.2%}" if cvar95 else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Text("RISK-ADJUSTED PERFORMANCE", size=15, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Row([
            _kpi("Sharpe", f"{sharpe:.2f}" if sharpe else "N/A", "#00ff9d" if sharpe > 0 else "#ff3366"),
            _kpi("Sortino", f"{sortino:.2f}" if sortino else "N/A", "#00ff9d" if sortino > 0 else "#ff3366"),
            _kpi("Calmar", f"{calmar:.2f}" if calmar else "N/A", "#00ff9d" if calmar > 0 else "#ff3366"),
            _kpi("Tail Ratio", f"{tail_ratio_val:.2f}" if tail_ratio_val else "N/A", "#00ff9d" if tail_ratio_val > 1 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Text("MARKET SENSITIVITY", size=15, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(ft.Row([
            _kpi("Beta (SPY)", f"{beta:.2f}" if beta else "N/A", "#ffd700"),
            _kpi("Alpha (CAPM)", f"{alpha:.2%}" if alpha else "N/A", "#00ff9d" if alpha > 0 else "#ff3366"),
            _kpi("Downside Dev", f"{downside_dev:.1%}" if downside_dev else "N/A", "#ff9900"),
            _kpi("Treynor", f"{ra.get('treynor', 0):.2f}" if ra.get('treynor', 0) else "N/A", "#00ff9d" if ra.get('treynor', 0) > 0 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Button("COMPUTE RADAR CHART", bgcolor="#00ff9d", color="#0a0a0a",
                       style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                       on_click=_compute))
        col.controls.append(radar_container)
        return _card(col)


    def diversification_tab():
        result_container = ft.Container(
            content=ft.Text("Click 'Compute' to calculate diversification score", size=14, color="#aaaaaa"),
            padding=10,
        )
        def _compute(e):
            result_container.content = ft.Column([
                ft.ProgressRing(width=30, height=30, stroke_width=3, color="#00ff9d"),
                ft.Text("Computing...", size=12, color="#888888"),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER)
            page.update()
            try:
                score = data.generate_diversification_score()
                result_container.content = ft.Text(score, size=18, color="#ffffff", font_family="Consolas")
            except Exception as ex:
                result_container.content = ft.Text(f"Error: {ex}", size=14, color="#ff3366")
            page.update()
        return _card(ft.Column([
            ft.Text("DIVERSIFICATION SCORE", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            ft.Button("COMPUTE", bgcolor="#00ff9d", color="#0a0a0a",
                       style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                       on_click=_compute),
            result_container,
        ], spacing=15))

    def market_regime_tab():
        regime = data.detect_market_regime()
        s = data.portfolio_summary_stats()
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        # Compute regime indicators
        vol_20 = float(rs.tail(20).std() * np.sqrt(252)) if len(rs) >= 20 else 0
        vol_60 = float(rs.tail(60).std() * np.sqrt(252)) if len(rs) >= 60 else 0
        vol_all = s.get("ann_volatility", 0)
        mean_20 = float(rs.tail(20).mean() * 252) if len(rs) >= 20 else 0
        mean_60 = float(rs.tail(60).mean() * 252) if len(rs) >= 60 else 0
        # Trend detection
        if not rs.empty:
            cum = (1 + rs).cumprod()
            sma_20 = float(cum.tail(20).mean()) if len(cum) >= 20 else 0
            sma_50 = float(cum.tail(50).mean()) if len(cum) >= 50 else 0
            sma_200 = float(cum.tail(200).mean()) if len(cum) >= 200 else 0
            current = float(cum.iloc[-1]) if len(cum) > 0 else 0
            above_20 = current > sma_20 if sma_20 > 0 else False
            above_50 = current > sma_50 if sma_50 > 0 else False
            above_200 = current > sma_200 if sma_200 > 0 else False
            trend_score = sum([above_20, above_50, above_200])
            trend_label = "STRONG UPTREND" if trend_score == 3 else "UPTREND" if trend_score == 2 else "NEUTRAL" if trend_score == 1 else "DOWNTREND"
            trend_color = "#00ff9d" if trend_score >= 2 else "#ffd700" if trend_score == 1 else "#ff3366"
        else:
            trend_label = "N/A"
            trend_color = "#888888"
            above_20 = above_50 = above_200 = False
            trend_score = 0
        vol_regime = "HIGH VOL" if vol_20 > 0.25 else "NORMAL" if vol_20 > 0.12 else "LOW VOL"
        vol_color = "#ff3366" if vol_20 > 0.25 else "#ffd700" if vol_20 > 0.12 else "#00ff9d"
        momentum_20 = mean_20
        momentum_color = "#00ff9d" if momentum_20 > 0 else "#ff3366"

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("MARKET REGIME DETECTOR", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Container(
            content=ft.Text(regime, size=20, color="#ffffff", weight=ft.FontWeight.BOLD),
            bgcolor="#1a1a2e", padding=15, border_radius=10,
        ))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("TREND ANALYSIS", size=15, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(ft.Row([
            _kpi("Trend", trend_label, trend_color),
            _kpi("Above SMA-20", "YES" if above_20 else "NO", "#00ff9d" if above_20 else "#ff3366"),
            _kpi("Above SMA-50", "YES" if above_50 else "NO", "#00ff9d" if above_50 else "#ff3366"),
            _kpi("Above SMA-200", "YES" if above_200 else "NO", "#00ff9d" if above_200 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("VOLATILITY REGIME", size=15, weight=ft.FontWeight.BOLD, color="#ff9900"))
        col.controls.append(ft.Row([
            _kpi("Regime", vol_regime, vol_color),
            _kpi("20-Day Vol", f"{vol_20:.1%}" if vol_20 else "N/A", vol_color),
            _kpi("60-Day Vol", f"{vol_60:.1%}" if vol_60 else "N/A", "#ffd700"),
            _kpi("All-Time Vol", f"{vol_all:.1%}" if vol_all else "N/A", "#aaaaaa"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("MOMENTUM", size=15, weight=ft.FontWeight.BOLD, color="#9966ff"))
        col.controls.append(ft.Row([
            _kpi("20-Day Annualized", f"{momentum_20:.1%}" if momentum_20 else "N/A", momentum_color),
            _kpi("60-Day Annualized", f"{mean_60:.1%}" if mean_60 else "N/A", "#00ff9d" if mean_60 > 0 else "#ff3366"),
            _kpi("Trend Score", f"{trend_score}/3", trend_color),
            _kpi("Max Drawdown", f"{s.get('max_drawdown', 0):.1%}" if s.get('max_drawdown', 0) != 0 else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Text("Trend Score: 3=strong uptrend, 2=uptrend, 1=neutral, 0=downtrend (based on SMA crossovers)", size=10, color="#666666", italic=True))
        return _card(col)




    # ====================== NEW TAB BUILDERS ======================
    def drawdown_tab():
        dd = data.max_drawdown()
        rec = data.recovery_time()
        s = data.portfolio_summary_stats()
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        # Compute drawdown series stats
        dd_duration = 0
        time_underwater_pct = 0
        avg_dd = 0
        if not rs.empty:
            cum = (1 + rs).cumprod()
            running_max = cum.cummax()
            dd_series = (cum - running_max) / running_max
            time_underwater_pct = (dd_series < -0.001).sum() / len(dd_series) * 100 if len(dd_series) > 0 else 0
            avg_dd = float(dd_series[dd_series < 0].mean()) if (dd_series < 0).any() else 0
            # Max DD duration in days
            in_dd = dd_series < -0.001
            if in_dd.any():
                groups = (~in_dd).cumsum()
                dd_lengths = in_dd.groupby(groups).sum()
                dd_duration = int(dd_lengths.max()) if len(dd_lengths) > 0 else 0

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("DRAWDOWN ANALYSIS", size=22, weight=ft.FontWeight.BOLD, color="#ff3366"))
        col.controls.append(ft.Text("Complete drawdown history, duration, and recovery analysis", size=12, color="#aaaaaa"))
        col.controls.append(ft.Row([
            _kpi("Max Drawdown", f"{dd:.1%}" if dd != 0 else "N/A", "#ff3366"),
            _kpi("Avg Drawdown", f"{avg_dd:.1%}" if avg_dd != 0 else "N/A", "#ff9900"),
            _kpi("Max DD Duration", f"{dd_duration}d" if dd_duration > 0 else "N/A", "#ff3366"),
            _kpi("Time Underwater", f"{time_underwater_pct:.1f}%", "#ff9900" if time_underwater_pct > 50 else "#ffd700"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi("Max Recovery", f"{rec['max_recovery_days']}d" if rec['max_recovery_days'] > 0 else "N/A", "#ffd700"),
            _kpi("Avg Recovery", f"{rec.get('avg_recovery_days', 0):.0f}d" if rec.get('avg_recovery_days', 0) > 0 else "N/A", "#ffd700"),
            _kpi("In Drawdown?", "YES" if rec['currently_in_drawdown'] else "NO", "#ff3366" if rec['currently_in_drawdown'] else "#00ff9d"),
            _kpi("Current DD Days", f"{rec['current_dd_days']}d" if rec['current_dd_days'] > 0 else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi("Calmar Ratio", f"{s.get('calmar', 0):.2f}" if s.get('calmar', 0) != 0 else "N/A", "#00ff9d" if s.get('calmar', 0) > 0 else "#ff3366"),
            _kpi("VaR 95%", f"{s.get('var_95', 0):.2%}" if s.get('var_95', 0) != 0 else "N/A", "#ff3366"),
            _kpi("CVaR 95%", f"{s.get('cvar_95', 0):.2%}" if s.get('cvar_95', 0) != 0 else "N/A", "#ff3366"),
            _kpi("Volatility", f"{s.get('ann_volatility', 0):.1%}" if s.get('ann_volatility', 0) != 0 else "N/A", "#ff9900"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        # --- Drawdown chart with toggles ---
        dd_opts = {'dollar': False, 'underwater': False, 'recovery': False}
        dd_chart_c = ft.Container(content=_chart_image(data.chart_drawdown()))
        def _dd_refresh():
            dd_chart_c.content = _chart_image(data.chart_drawdown(
                show_dollar=dd_opts['dollar'], show_underwater=dd_opts['underwater'],
                show_recovery_bands=dd_opts['recovery']))
            page.update()
        def _dd_tog(key):
            def handler(e):
                dd_opts[key] = e.control.value
                _dd_refresh()
            return handler
        dd_toggles = ft.Row([
            ft.Switch(label="Dollar ($)", value=False, active_color="#ff3366",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_dd_tog('dollar')),
            ft.Switch(label="Underwater Shade", value=False, active_color="#ff9900",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_dd_tog('underwater')),
            ft.Switch(label="Recovery Bands", value=False, active_color="#ffd700",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_dd_tog('recovery')),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)
        col.controls.append(ft.Text("DRAWDOWN CHART", size=15, weight=ft.FontWeight.BOLD, color="#ff3366"))
        col.controls.append(dd_toggles)
        col.controls.append(dd_chart_c)
        return _card(col)

    def holdings_bar_tab():
        holdings_bar_state = {'mode': '$'}
        bar_chart_container = ft.Container(
            content=_chart_image(data.chart_holdings_bar(mode='$')),
            padding=0,
        )

        def on_bar_mode_change(e):
            holdings_bar_state['mode'] = e.control.value
            bar_chart_container.content = _chart_image(data.chart_holdings_bar(mode=holdings_bar_state['mode']))
            page.update()

        bar_mode_dropdown = ft.Dropdown(
            value="$", width=160,
            options=[
                ft.dropdown.Option("$", "Market Value ($)"),
                ft.dropdown.Option("%", "Weight (%)"),
                ft.dropdown.Option("gl", "Gain/Loss ($)"),
                ft.dropdown.Option("gl%", "Gain/Loss (%)"),
                ft.dropdown.Option("cb", "Cost Basis ($)"),
            ],
            on_select=on_bar_mode_change,
            border_color="#ffd700", color="#ffffff", bgcolor="#1a1a2e",
        )

        return _card(ft.Column([
            ft.Text("HOLDINGS BAR CHART", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"),
            ft.Text("All open positions", size=12, color="#aaaaaa"),
            ft.Row([
                ft.Text("Display:", size=12, color="#aaaaaa"),
                bar_mode_dropdown,
            ], spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            bar_chart_container,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))

    def returns_dist_tab():
        hist_opts = {'kde': False, 'cvar': False, 'normal': False, 'log': False}
        hist_chart_c = ft.Container(content=_chart_image(data.chart_returns_histogram()))
        def _hist_refresh():
            hist_chart_c.content = _chart_image(data.chart_returns_histogram(
                show_kde=hist_opts['kde'], show_cvar=hist_opts['cvar'],
                show_normal=hist_opts['normal'], log_returns=hist_opts['log']))
            page.update()
        def _hist_tog(key):
            def handler(e):
                hist_opts[key] = e.control.value
                _hist_refresh()
            return handler
        hist_toggles = ft.Row([
            ft.Switch(label="KDE Curve", value=False, active_color="#00bfff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_hist_tog('kde')),
            ft.Switch(label="CVaR Line", value=False, active_color="#ff9900",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_hist_tog('cvar')),
            ft.Switch(label="Normal Fit", value=False, active_color="#9966ff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_hist_tog('normal')),
            ft.Switch(label="Log Returns", value=False, active_color="#ffd700",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_hist_tog('log')),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)
        return _card(ft.Column([
            ft.Text("RETURNS DISTRIBUTION", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            hist_toggles,
            hist_chart_c,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))

    def sector_tab():
        return _card(ft.Column([
            ft.Text("SECTOR BREAKDOWN", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"),
            _chart_image(data.chart_sector_pie()),
        ], scroll=ft.ScrollMode.AUTO, spacing=15))


    def rolling_sharpe_tab():
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        # Compute rolling sharpe stats
        current_sharpe = 0
        avg_sharpe = 0
        min_sharpe = 0
        max_sharpe = 0
        pct_above_1 = 0
        if len(rs) >= 60:
            rolling_s = rs.rolling(60).mean() / rs.rolling(60).std() * np.sqrt(252)
            rolling_s = rolling_s.dropna()
            if len(rolling_s) > 0:
                current_sharpe = float(rolling_s.iloc[-1])
                avg_sharpe = float(rolling_s.mean())
                min_sharpe = float(rolling_s.min())
                max_sharpe = float(rolling_s.max())
                pct_above_1 = float((rolling_s > 1).sum() / len(rolling_s) * 100)
        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("ROLLING SHARPE RATIO", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text("60-day rolling window annualized Sharpe ratio", size=12, color="#aaaaaa"))
        col.controls.append(ft.Row([
            _kpi("Current", f"{current_sharpe:.2f}" if current_sharpe else "N/A", "#00ff9d" if current_sharpe > 1 else "#ffd700" if current_sharpe > 0 else "#ff3366"),
            _kpi("Average", f"{avg_sharpe:.2f}" if avg_sharpe else "N/A", "#00ff9d" if avg_sharpe > 0 else "#ff3366"),
            _kpi("Min", f"{min_sharpe:.2f}" if min_sharpe else "N/A", "#ff3366"),
            _kpi("Max", f"{max_sharpe:.2f}" if max_sharpe else "N/A", "#00ff9d"),
            _kpi("% Above 1.0", f"{pct_above_1:.1f}%", "#00ff9d" if pct_above_1 > 50 else "#ffd700"),
        ], spacing=6))
        # --- Rolling Sharpe chart with toggles ---
        rs_opts = {'window': 60, 'sortino': False, 'avg': False}
        rs_chart_c = ft.Container(content=_chart_image(data.chart_rolling_sharpe()))
        def _rs_refresh():
            rs_chart_c.content = _chart_image(data.chart_rolling_sharpe(
                window=rs_opts['window'], show_sortino=rs_opts['sortino'], show_avg=rs_opts['avg']))
            page.update()
        def _rs_tog(key):
            def handler(e):
                rs_opts[key] = e.control.value
                _rs_refresh()
            return handler
        def _rs_win(e):
            try:
                rs_opts['window'] = int(e.control.value)
            except Exception:
                rs_opts['window'] = 60
            _rs_refresh()
        rs_toggles = ft.Row([
            ft.Text("Window:", size=11, color="#aaaaaa"),
            ft.Dropdown(value="60", width=90, options=[
                ft.dropdown.Option("30", "30d"), ft.dropdown.Option("60", "60d"),
                ft.dropdown.Option("90", "90d"), ft.dropdown.Option("120", "120d"),
            ], on_select=_rs_win, border_color="#00ff9d", color="#ffffff", bgcolor="#1a1a2e"),
            ft.Switch(label="Sortino Overlay", value=False, active_color="#ff9900",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_rs_tog('sortino')),
            ft.Switch(label="Show Average", value=False, active_color="#00bfff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_rs_tog('avg')),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)
        col.controls.append(rs_toggles)
        col.controls.append(rs_chart_c)
        return _card(col)

    def rolling_vol_tab():
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        current_vol = 0
        avg_vol = 0
        min_vol = 0
        max_vol = 0
        vol_regime = "N/A"
        if len(rs) >= 30:
            rolling_v = rs.rolling(30).std() * np.sqrt(252)
            rolling_v = rolling_v.dropna()
            if len(rolling_v) > 0:
                current_vol = float(rolling_v.iloc[-1])
                avg_vol = float(rolling_v.mean())
                min_vol = float(rolling_v.min())
                max_vol = float(rolling_v.max())
                vol_regime = "HIGH" if current_vol > avg_vol * 1.5 else "ELEVATED" if current_vol > avg_vol else "NORMAL" if current_vol > avg_vol * 0.5 else "LOW"
        vol_color = "#ff3366" if vol_regime == "HIGH" else "#ff9900" if vol_regime == "ELEVATED" else "#ffd700" if vol_regime == "NORMAL" else "#00ff9d"
        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("ROLLING VOLATILITY", size=22, weight=ft.FontWeight.BOLD, color="#ff9900"))
        col.controls.append(ft.Text("30-day rolling window annualized volatility", size=12, color="#aaaaaa"))
        col.controls.append(ft.Row([
            _kpi("Current", f"{current_vol:.1%}" if current_vol else "N/A", vol_color),
            _kpi("Average", f"{avg_vol:.1%}" if avg_vol else "N/A", "#ffd700"),
            _kpi("Min", f"{min_vol:.1%}" if min_vol else "N/A", "#00ff9d"),
            _kpi("Max", f"{max_vol:.1%}" if max_vol else "N/A", "#ff3366"),
            _kpi("Regime", vol_regime, vol_color),
        ], spacing=6))
        # --- Rolling Vol chart with toggles ---
        rv_opts = {'window': 30, 'bands': False, 'regime': False}
        rv_chart_c = ft.Container(content=_chart_image(data.chart_rolling_volatility()))
        def _rv_refresh():
            rv_chart_c.content = _chart_image(data.chart_rolling_volatility(
                window=rv_opts['window'], show_bands=rv_opts['bands'], show_regime=rv_opts['regime']))
            page.update()
        def _rv_tog(key):
            def handler(e):
                rv_opts[key] = e.control.value
                _rv_refresh()
            return handler
        def _rv_win(e):
            try:
                rv_opts['window'] = int(e.control.value)
            except Exception:
                rv_opts['window'] = 30
            _rv_refresh()
        rv_toggles = ft.Row([
            ft.Text("Window:", size=11, color="#aaaaaa"),
            ft.Dropdown(value="30", width=90, options=[
                ft.dropdown.Option("20", "20d"), ft.dropdown.Option("30", "30d"),
                ft.dropdown.Option("60", "60d"), ft.dropdown.Option("90", "90d"),
            ], on_select=_rv_win, border_color="#ff9900", color="#ffffff", bgcolor="#1a1a2e"),
            ft.Switch(label="±1σ Bands", value=False, active_color="#ffd700",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_rv_tog('bands')),
            ft.Switch(label="Regime Shade", value=False, active_color="#ff3366",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_rv_tog('regime')),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)
        col.controls.append(rv_toggles)
        col.controls.append(rv_chart_c)
        return _card(col)

    def monthly_heatmap_tab():
        hm_container = ft.Container(
            content=ft.Text("Click 'Compute' to generate monthly heatmap", size=14, color="#aaaaaa"),
            padding=10,
        )
        def _compute(e):
            hm_container.content = ft.Column([
                ft.ProgressRing(width=30, height=30, stroke_width=3, color="#ffd700"),
                ft.Text("Generating heatmap...", size=12, color="#888888"),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER)
            page.update()
            try:
                hm_container.content = _chart_image(data.chart_monthly_heatmap())
            except Exception as ex:
                hm_container.content = ft.Text(f"Error: {ex}", size=14, color="#ff3366")
            page.update()
        return _card(ft.Column([
            ft.Text("MONTHLY RETURNS HEATMAP", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"),
            ft.Button("COMPUTE", bgcolor="#ffd700", color="#0a0a0a",
                       style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                       on_click=_compute),
            hm_container,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))


    def summary_stats_tab():
        stats_container = ft.Container(
            content=ft.Text("Click 'Compute' to load summary statistics", size=14, color="#aaaaaa"),
            padding=10,
        )
        def _compute(e):
            stats_container.content = ft.Column([
                ft.ProgressRing(width=30, height=30, stroke_width=3, color="#00ff9d"),
                ft.Text("Computing summary stats...", size=12, color="#888888"),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER)
            page.update()
            try:
                s = data.portfolio_summary_stats()
                ra = data.risk_adjusted_returns()
                pf_val = data.profit_factor()
                wl = data.win_loss_streaks()
                rec = data.recovery_time()
                rs = data.returns_series
                def _kpi(label, value, color="#ffd700"):
                    return ft.Container(
                        content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2),
                        bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True,
                    )
                def _kpi_sm(label, value, color="#ffd700"):
                    return ft.Container(
                        content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(str(value), size=13, weight=ft.FontWeight.BOLD, color=color)], spacing=1),
                        bgcolor="#1a1a2e", padding=6, border_radius=8, expand=True,
                    )
                def _v(val, fmt=".2f"):
                    if val == 0: return "N/A"
                    return f"{val:{fmt}}"
                gl = s['total_gain_loss']
                gl_c = "#00ff9d" if gl >= 0 else "#ff3366"
                # Extra computed stats
                avg_win = float(rs[rs > 0].mean()) if not rs.empty and (rs > 0).any() else 0
                avg_loss = float(rs[rs < 0].mean()) if not rs.empty and (rs < 0).any() else 0
                payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0
                tail_ratio_val = 0
                if not rs.empty and len(rs) > 10:
                    p95 = float(np.percentile(rs, 95))
                    p5 = float(np.percentile(rs, 5))
                    tail_ratio_val = abs(p95 / p5) if p5 != 0 else 0
                downside_dev = float(rs[rs < 0].std() * np.sqrt(252)) if not rs.empty and (rs < 0).any() else 0

                stats_container.content = ft.Column([
                    ft.Text("PORTFOLIO VALUE", size=14, weight=ft.FontWeight.BOLD, color="#ffd700"),
                    ft.Row([_kpi("Total Value", f"${s['total_value']:,.0f}"), _kpi("Cost Basis", f"${s.get('total_cost_basis', 0):,.0f}" if s.get('total_cost_basis') else "N/A", "#aaaaaa"), _kpi("Total G/L", f"${gl:,.0f}" if gl != 0 else "N/A", gl_c), _kpi("G/L %", f"{s.get('total_gain_pct', 0):+.1f}%" if s.get('total_gain_pct') else "N/A", gl_c), _kpi("Holdings", str(s['num_holdings']) if s['num_holdings'] > 0 else "0")], spacing=6),
                    ft.Divider(height=1, color="#222222"),
                    ft.Text("RETURN & RISK", size=14, weight=ft.FontWeight.BOLD, color="#00ff9d"),
                    ft.Row([_kpi("Ann. Return", f"{s['ann_return']:.1%}" if s['ann_return'] != 0 else "N/A", "#00ff9d"), _kpi("Ann. Vol", f"{s['ann_volatility']:.1%}" if s['ann_volatility'] != 0 else "N/A", "#ff3366"), _kpi("Max DD", f"{s['max_drawdown']:.1%}" if s['max_drawdown'] != 0 else "N/A", "#ff3366"), _kpi("Downside Dev", f"{downside_dev:.1%}" if downside_dev else "N/A", "#ff9900")], spacing=6),
                    ft.Divider(height=1, color="#222222"),
                    ft.Text("RISK-ADJUSTED RATIOS", size=14, weight=ft.FontWeight.BOLD, color="#00bfff"),
                    ft.Row([_kpi("Sharpe", _v(s['sharpe'])), _kpi("Sortino", _v(s['sortino'])), _kpi("Calmar", _v(s['calmar'])), _kpi("Treynor", _v(ra.get('treynor', 0)))], spacing=6),
                    ft.Divider(height=1, color="#222222"),
                    ft.Text("TAIL RISK", size=14, weight=ft.FontWeight.BOLD, color="#ff3366"),
                    ft.Row([_kpi("VaR 95%", f"{s['var_95']:.2%}" if s['var_95'] != 0 else "N/A", "#ff3366"), _kpi("CVaR 95%", f"{s['cvar_95']:.2%}" if s['cvar_95'] != 0 else "N/A", "#ff3366"), _kpi("Tail Ratio", f"{tail_ratio_val:.2f}" if tail_ratio_val else "N/A", "#00ff9d" if tail_ratio_val > 1 else "#ff3366"), _kpi("Skewness", _v(s['skewness'], ".3f"), "#00ff9d" if s['skewness'] > 0 else "#ff3366")], spacing=6),
                    ft.Divider(height=1, color="#222222"),
                    ft.Text("TRADING PERFORMANCE", size=14, weight=ft.FontWeight.BOLD, color="#9966ff"),
                    ft.Row([_kpi("Win Rate", f"{s['win_rate']:.0%}" if s['win_rate'] != 0 else "N/A", "#00ff9d"), _kpi("Profit Factor", f"{pf_val:.2f}" if pf_val else "N/A", "#00ff9d" if pf_val > 1 else "#ff3366"), _kpi("Payoff Ratio", f"{payoff:.2f}" if payoff else "N/A", "#00ff9d" if payoff > 1 else "#ff3366"), _kpi("Avg Win", f"{avg_win:.2%}" if avg_win else "N/A", "#00ff9d")], spacing=6),
                    ft.Row([_kpi("Avg Loss", f"{avg_loss:.2%}" if avg_loss else "N/A", "#ff3366"), _kpi("Best Day", f"{s['best_day']:.2%}" if s['best_day'] != 0 else "N/A", "#00ff9d"), _kpi("Worst Day", f"{s['worst_day']:.2%}" if s['worst_day'] != 0 else "N/A", "#ff3366"), _kpi("Kurtosis", _v(s['kurtosis'], ".3f"), "#ffd700")], spacing=6),
                    ft.Divider(height=1, color="#222222"),
                    ft.Text("CAPM & MARKET", size=14, weight=ft.FontWeight.BOLD, color="#ffd700"),
                    ft.Row([_kpi("Beta (SPY)", _v(ra.get('beta', 0)), "#ffd700"), _kpi("Alpha", f"{ra.get('alpha', 0):.2%}" if ra.get('alpha') else "N/A", "#00ff9d" if ra.get('alpha', 0) > 0 else "#ff3366"), _kpi("Info Ratio", _v(ra.get('info_ratio', 0)), "#00ff9d" if ra.get('info_ratio', 0) > 0 else "#ff3366"), _kpi("Win Streak", f"{wl['longest_win']}d" if wl['longest_win'] > 0 else "N/A", "#00ff9d")], spacing=6),
                    ft.Divider(height=1, color="#222222"),
                    ft.Text("RECOVERY & STREAKS", size=14, weight=ft.FontWeight.BOLD, color="#ff9900"),
                    ft.Row([
                        _kpi_sm("Max Recovery", f"{rec['max_recovery_days']}d" if rec['max_recovery_days'] > 0 else "N/A"),
                        _kpi_sm("Pos Days", str(s.get('positive_days', 0)) if s.get('positive_days') else "N/A", "#00ff9d"),
                        _kpi_sm("Neg Days", str(s.get('negative_days', 0)) if s.get('negative_days') else "N/A", "#ff3366"),
                        _kpi_sm("Loss Streak", f"{wl['longest_loss']}d" if wl['longest_loss'] > 0 else "N/A", "#ff3366"),
                        _kpi_sm("In DD?", "YES" if rec['currently_in_drawdown'] else "NO", "#ff3366" if rec['currently_in_drawdown'] else "#00ff9d"),
                    ], spacing=4),
                ], spacing=6)
            except Exception as ex:
                stats_container.content = ft.Text(f"Error: {ex}", size=14, color="#ff3366")
            page.update()
        return _card(ft.Column([
            ft.Text("PORTFOLIO SUMMARY STATS", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            ft.Text("Complete statistical overview — click Compute to load all metrics", size=12, color="#aaaaaa"),
            ft.Button("COMPUTE", bgcolor="#00ff9d", color="#0a0a0a",
                       style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                       on_click=_compute),
            stats_container,
        ], scroll=ft.ScrollMode.AUTO, spacing=8))

    def top_movers_tab():
        gainers = data.top_gainers(5)
        losers = data.top_losers(5)
        col = ft.Column(spacing=10)
        col.controls.append(ft.Text("TOP GAINERS", size=18, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        if gainers:
            for g in gainers:
                col.controls.append(ft.Row([
                    ft.Text(g['symbol'], size=14, color="#ffffff", width=80, weight=ft.FontWeight.BOLD),
                    ft.Text(f"+{g['gain_pct']:.1f}%", size=14, color="#00ff9d", width=80),
                    ft.Text(f"${g['gain_dollar']:,.0f}", size=14, color="#00ff9d"),
                ], spacing=10))
        else:
            col.controls.append(ft.Text("Import data to see top gainers", size=14, color="#aaaaaa"))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("TOP LOSERS", size=18, weight=ft.FontWeight.BOLD, color="#ff3366"))
        if losers:
            for lo in losers:
                col.controls.append(ft.Row([
                    ft.Text(lo['symbol'], size=14, color="#ffffff", width=80, weight=ft.FontWeight.BOLD),
                    ft.Text(f"{lo['gain_pct']:.1f}%", size=14, color="#ff3366", width=80),
                    ft.Text(f"${lo['gain_dollar']:,.0f}", size=14, color="#ff3366"),
                ], spacing=10))
        else:
            col.controls.append(ft.Text("Import data to see top losers", size=14, color="#aaaaaa"))
        return _card(ft.Column([
            ft.Text("TOP MOVERS", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"),
            col,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))


    def attribution_tab():
        attr = data.performance_attribution()
        if not attr:
            content = ft.Text("Import data for performance attribution", size=16, color="#aaaaaa")
        else:
            rows = []
            for a in attr[:15]:
                c = "#00ff9d" if a['contribution'] >= 0 else "#ff3366"
                rows.append(ft.DataRow(cells=[
                    ft.DataCell(ft.Text(a['symbol'], color="#ffffff", weight=ft.FontWeight.BOLD)),
                    ft.DataCell(ft.Text(f"{a['return']:.1%}", color="#00ff9d" if a['return'] >= 0 else "#ff3366")),
                    ft.DataCell(ft.Text(f"{a['weight']:.1%}", color="#ffffff")),
                    ft.DataCell(ft.Text(f"{a['contribution']:.2%}", color=c)),
                ]))
            content = ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("Symbol", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Return", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Weight", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Contribution", color="#00ff9d")),
                ],
                rows=rows, heading_row_color="#1a1a2e",
            )
        return _card(ft.Column([
            ft.Text("PERFORMANCE ATTRIBUTION", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"),
            content,
        ], scroll=ft.ScrollMode.AUTO, spacing=15))


    # ====================== BENCHMARK / TRADE LOG / INCOME TABS ======================
    def benchmark_tab():
        bm = data.benchmark_comparison()
        all_benchmarks = ['SPY', 'QQQ', 'IWM', 'BTC-USD']
        # Also add user's individual holdings as possible overlays
        user_syms = []
        if not data.holdings.empty:
            user_syms = [s for s in data.holdings['symbol'].unique().tolist() if s and len(s) <= 10]
        # Colors for each possible line
        line_colors = {
            'Portfolio': '#00ff9d', 'SPY': '#ffd700', 'QQQ': '#ff3366',
            'IWM': '#00bfff', 'BTC-USD': '#ff9900', 'DIA': '#9966ff',
            'VTI': '#66ff66', 'GLD': '#cccc00', 'TLT': '#ff6699',
        }
        # Default: all OFF (none selected)
        active_lines = {'Portfolio': False}
        for bm_sym in all_benchmarks:
            active_lines[bm_sym] = False
        for sym in user_syms:
            if sym not in active_lines:
                active_lines[sym] = False

        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(value, size=14, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=8, border_radius=8, expand=True)

        # Build relative performance KPIs
        relative_kpis = []
        port_stats = data.portfolio_summary_stats()
        port_ann_ret = port_stats.get('ann_return', 0) if port_stats else 0
        port_ann_vol = port_stats.get('ann_vol', 0) if port_stats else 0
        if bm and port_ann_ret != 0:
            relative_kpis.append(ft.Text("RELATIVE PERFORMANCE", size=14, weight=ft.FontWeight.BOLD, color="#9966ff"))
            rel_row = []
            for b in bm:
                bm_ret = b.get('ann_return', 0)
                excess = port_ann_ret - bm_ret if bm_ret else 0
                rel_row.append(_kpi(f"vs {b['symbol']}", f"{excess:+.1%}" if excess else "N/A", "#00ff9d" if excess > 0 else "#ff3366"))
            relative_kpis.append(ft.Row(rel_row, spacing=4))
            # Portfolio's own stats
            relative_kpis.append(ft.Row([
                _kpi("Portfolio Ann. Ret", f"{port_ann_ret:.1%}" if port_ann_ret else "N/A", "#00ff9d" if port_ann_ret > 0 else "#ff3366"),
                _kpi("Portfolio Ann. Vol", f"{port_ann_vol:.1%}" if port_ann_vol else "N/A", "#ff9900"),
            ], spacing=4))
            relative_kpis.append(ft.Divider(height=1, color="#333333"))

        # Build benchmark table
        if not bm:
            table_content = ft.Text("Loading benchmark data... (requires internet)", size=16, color="#aaaaaa")
        else:
            rows = []
            for b in bm:
                tr = b['total_return']
                corr = b['correlation']
                tr_str = f"{tr:.1%}" if tr is not None and not (isinstance(tr, float) and np.isnan(tr)) else "N/A"
                tr_color = "#00ff9d" if isinstance(tr, (int, float)) and not np.isnan(tr) and tr >= 0 else "#ff3366" if isinstance(tr, (int, float)) and not np.isnan(tr) else "#888888"
                corr_str = f"{corr:.2f}" if corr is not None else "N/A"
                corr_c = "#00ff9d" if corr is not None and corr > 0.5 else "#ffd700" if corr is not None and corr > 0 else "#ff3366" if corr is not None else "#888888"
                rows.append(ft.DataRow(cells=[
                    ft.DataCell(ft.Text(b['symbol'], color="#ffffff", weight=ft.FontWeight.BOLD)),
                    ft.DataCell(ft.Text(f"{b['ann_return']:.1%}", color="#00ff9d" if b['ann_return'] >= 0 else "#ff3366")),
                    ft.DataCell(ft.Text(f"{b['ann_vol']:.1%}", color="#ff3366")),
                    ft.DataCell(ft.Text(tr_str, color=tr_color)),
                    ft.DataCell(ft.Text(corr_str, color=corr_c)),
                ]))
            table_content = ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("Benchmark", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Ann. Return", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Ann. Vol", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Total Return", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Correlation", color="#00ff9d")),
                ],
                rows=rows, heading_row_color="#1a1a2e",
            )

        # Time range state
        current_timerange = {'value': 'ALL'}

        # Chart container that will be updated on toggle - start empty since none selected
        chart_container = ft.Container(
            content=ft.Text("Select benchmarks to compare", color="#aaaaaa", size=14),
            padding=0,
        )

        # Correlation & spread overlay state
        bm_chart_opts = {'corr_labels': False, 'spread': False}

        def _rebuild_chart():
            selected = [s for s, on in active_lines.items() if on and s != 'Portfolio']
            show_portfolio = active_lines.get('Portfolio', True)
            tr = current_timerange['value']
            if not selected and not show_portfolio:
                chart_container.content = ft.Text("Select at least one line to display", color="#aaaaaa", size=14)
            else:
                chart_container.content = _chart_image(
                    data.chart_benchmark_overlay(benchmarks=selected if selected else None,
                                                  show_portfolio=show_portfolio, timerange=tr,
                                                  show_corr_labels=bm_chart_opts['corr_labels'],
                                                  show_spread=bm_chart_opts['spread'])
                )
            page.update()

        def _on_toggle(sym):
            def handler(e):
                active_lines[sym] = e.control.value
                _rebuild_chart()
            return handler

        def _on_timerange(tr):
            def handler(e):
                current_timerange['value'] = tr
                for btn in timerange_row.controls:
                    if hasattr(btn, 'data'):
                        if btn.data == tr:
                            btn.bgcolor = '#00ff9d'
                            btn.color = '#0a0a0a'
                        else:
                            btn.bgcolor = '#1a1a2e'
                            btn.color = '#aaaaaa'
                _rebuild_chart()
            return handler

        # Time range buttons
        timerange_options = ['1D', '1W', '1M', '3M', '6M', '1Y', '5Y', 'ALL']
        tr_buttons = []
        for tr in timerange_options:
            is_active = (tr == 'ALL')
            tr_buttons.append(
                ft.Button(
                    tr, data=tr,
                    bgcolor='#00ff9d' if is_active else '#1a1a2e',
                    color='#0a0a0a' if is_active else '#aaaaaa',
                    style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8),
                                         padding=ft.Padding(left=12, right=12, top=6, bottom=6)),
                    on_click=_on_timerange(tr),
                    height=32,
                )
            )
        timerange_row = ft.Row(controls=tr_buttons, spacing=4, wrap=True)

        # Build toggle switches - grouped into rows
        toggle_controls = []
        # Portfolio toggle first
        toggle_controls.append(
            ft.Container(
                content=ft.Row([
                    ft.Container(width=12, height=12, bgcolor=line_colors.get('Portfolio', '#00ff9d'),
                                 border_radius=6),
                    ft.Text("Portfolio", color="#ffffff", size=12, weight=ft.FontWeight.BOLD),
                    ft.Switch(value=False,
                              active_color="#00ff9d", on_change=_on_toggle('Portfolio')),
                ], spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                padding=ft.Padding(right=12),
            )
        )
        # Benchmark toggles
        for sym in all_benchmarks:
            c = line_colors.get(sym, '#ffffff')
            toggle_controls.append(
                ft.Container(
                    content=ft.Row([
                        ft.Container(width=12, height=12, bgcolor=c, border_radius=6),
                        ft.Text(sym, color="#ffffff", size=12, weight=ft.FontWeight.BOLD),
                        ft.Switch(value=False,
                                  active_color=c, on_change=_on_toggle(sym)),
                    ], spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                    padding=ft.Padding(right=12),
                )
            )
        # Individual holdings toggles (off by default)
        for sym in user_syms[:10]:
            if sym in all_benchmarks:
                continue
            c = line_colors.get(sym, '#888888')
            toggle_controls.append(
                ft.Container(
                    content=ft.Row([
                        ft.Container(width=12, height=12, bgcolor=c, border_radius=6),
                        ft.Text(sym, color="#aaaaaa", size=11),
                        ft.Switch(value=False, active_color="#00ff9d", on_change=_on_toggle(sym)),
                    ], spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                    padding=ft.Padding(right=12),
                )
            )

        toggle_row = ft.Row(
            controls=toggle_controls,
            wrap=True, spacing=4, run_spacing=4,
        )

        # Correlation / spread overlay toggles
        def _bm_opt_tog(key):
            def handler(e):
                bm_chart_opts[key] = e.control.value
                _rebuild_chart()
            return handler
        overlay_toggles = ft.Row([
            ft.Switch(label="Correlation Labels (ρ)", value=False, active_color="#9966ff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_bm_opt_tog('corr_labels')),
            ft.Switch(label="Spread Shading", value=False, active_color="#00bfff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_bm_opt_tog('spread')),
        ], spacing=8)

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("BENCHMARK COMPARISON", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text("Compare portfolio performance against major benchmarks", size=12, color="#aaaaaa"))
        for kpi in relative_kpis:
            col.controls.append(kpi)
        col.controls.append(table_content)
        col.controls.append(ft.Container(
            content=ft.Column([
                ft.Text("Toggle Lines:", size=13, color="#aaaaaa", weight=ft.FontWeight.BOLD),
                toggle_row,
                ft.Divider(height=1, color="#333333"),
                ft.Text("Time Range:", size=13, color="#aaaaaa", weight=ft.FontWeight.BOLD),
                timerange_row,
                ft.Divider(height=1, color="#333333"),
                ft.Text("Chart Overlays:", size=13, color="#aaaaaa", weight=ft.FontWeight.BOLD),
                overlay_toggles,
            ], spacing=6),
            bgcolor="#1a1a2e", border_radius=8, padding=10, margin=ft.Margin(top=8, bottom=4),
        ))
        col.controls.append(chart_container)
        return _card(col)

    def trade_log_tab():
        trades = data.get_trade_log(80)
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(value, size=14, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=8, border_radius=8, expand=True)
        if not trades:
            content = ft.Text("No trade data loaded. Import data first.", size=16, color="#aaaaaa")
            summary_kpis = []
        else:
            # Compute trade summary stats
            total_trades = len(trades)
            total_gl = sum(t['gain_loss'] for t in trades)
            winners = [t for t in trades if t['gain_loss'] >= 0]
            losers = [t for t in trades if t['gain_loss'] < 0]
            n_win = len(winners)
            n_lose = len(losers)
            win_rate = n_win / total_trades * 100 if total_trades else 0
            avg_gl = total_gl / total_trades if total_trades else 0
            avg_win = sum(t['gain_loss'] for t in winners) / n_win if n_win else 0
            avg_loss = sum(t['gain_loss'] for t in losers) / n_lose if n_lose else 0
            biggest_win = max((t['gain_loss'] for t in trades), default=0)
            biggest_loss = min((t['gain_loss'] for t in trades), default=0)
            unique_syms = len(set(t['symbol'] for t in trades))
            total_value = sum(t['quantity'] * t['price'] for t in trades)
            summary_kpis = [
                ft.Text("TRADE SUMMARY", size=14, weight=ft.FontWeight.BOLD, color="#00bfff"),
                ft.Row([
                    _kpi("Total Trades", str(total_trades), "#00bfff"),
                    _kpi("Net G/L", f"${total_gl:,.0f}", "#00ff9d" if total_gl >= 0 else "#ff3366"),
                    _kpi("Win Rate", f"{win_rate:.1f}%", "#00ff9d" if win_rate >= 50 else "#ff3366"),
                    _kpi("Winners", str(n_win), "#00ff9d"),
                    _kpi("Losers", str(n_lose), "#ff3366"),
                ], spacing=4),
                ft.Row([
                    _kpi("Avg G/L", f"${avg_gl:,.0f}", "#00ff9d" if avg_gl >= 0 else "#ff3366"),
                    _kpi("Avg Win", f"${avg_win:,.0f}", "#00ff9d"),
                    _kpi("Avg Loss", f"${avg_loss:,.0f}", "#ff3366"),
                    _kpi("Best Trade", f"${biggest_win:,.0f}", "#00ff9d"),
                    _kpi("Worst Trade", f"${biggest_loss:,.0f}", "#ff3366"),
                ], spacing=4),
                ft.Row([
                    _kpi("Unique Symbols", str(unique_syms), "#9966ff"),
                    _kpi("Total Value", f"${total_value:,.0f}", "#ffd700"),
                ], spacing=4),
                ft.Divider(height=1, color="#333333"),
            ]
            rows = []
            for t in trades[:50]:
                gl_c = "#00ff9d" if t['gain_loss'] >= 0 else "#ff3366"
                trade_value = t['quantity'] * t['price']
                rows.append(ft.DataRow(cells=[
                    ft.DataCell(ft.Text(t['date'], color="#aaaaaa")),
                    ft.DataCell(ft.Text(t['symbol'], color="#ffffff", weight=ft.FontWeight.BOLD)),
                    ft.DataCell(ft.Text(f"{t['quantity']:.2f}", color="#ffffff")),
                    ft.DataCell(ft.Text(f"${t['price']:,.2f}", color="#ffd700")),
                    ft.DataCell(ft.Text(f"${trade_value:,.0f}", color="#00bfff")),
                    ft.DataCell(ft.Text(f"${t['cost_basis']:,.0f}", color="#aaaaaa")),
                    ft.DataCell(ft.Text(f"${t['gain_loss']:,.0f}", color=gl_c)),
                ]))
            content = ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("Date", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Symbol", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Qty", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Price", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Value", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Cost Basis", color="#00ff9d")),
                    ft.DataColumn(ft.Text("G/L", color="#00ff9d")),
                ],
                rows=rows, heading_row_color="#1a1a2e",
            )
        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("TRADE LOG", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text(f"Showing latest {min(50, len(trades))} of {len(trades)} records", size=12, color="#aaaaaa"))
        for kpi in summary_kpis:
            col.controls.append(kpi)
        col.controls.append(content)
        # Time hierarchy: activity breakdown by year/month/quarter
        time_h = data.get_time_hierarchy()
        if time_h is not None and not time_h.empty:
            col.controls.append(ft.Divider(height=1, color="#333333"))
            col.controls.append(ft.Text("ACTIVITY BY TIME PERIOD", size=14, weight=ft.FontWeight.BOLD, color="#9966ff"))
            th_rows = []
            for _, r in time_h.head(24).iterrows():
                yr = int(r.get('year', 0)) if pd.notna(r.get('year')) else 0
                qtr = int(r.get('quarter', 0)) if pd.notna(r.get('quarter')) else 0
                mo = int(r.get('month', 0)) if pd.notna(r.get('month')) else 0
                recs = int(r.get('records', 0)) if pd.notna(r.get('records')) else 0
                syms = int(r.get('symbols', 0)) if pd.notna(r.get('symbols')) else 0
                th_rows.append(ft.DataRow(cells=[
                    ft.DataCell(ft.Text(f"{yr}", color="#aaaaaa")),
                    ft.DataCell(ft.Text(f"Q{qtr}", color="#ffffff")),
                    ft.DataCell(ft.Text(f"{mo:02d}", color="#ffffff")),
                    ft.DataCell(ft.Text(str(recs), color="#00bfff")),
                    ft.DataCell(ft.Text(str(syms), color="#9966ff")),
                ]))
            col.controls.append(ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("Year", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Quarter", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Month", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Records", color="#00ff9d")),
                    ft.DataColumn(ft.Text("Symbols", color="#00ff9d")),
                ],
                rows=th_rows, heading_row_color="#1a1a2e",
            ))
        return _card(col)
    def correlation_dive_tab():
        cd = data.correlation_deep_dive()
        corr_mat = data.correlation_matrix()
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(value, size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        def _kpi_sm(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(value, size=13, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=6, border_radius=8, expand=True)
        most = cd['most_correlated']
        least = cd['least_correlated']
        # Extra correlation stats
        n_pairs = len(cd['pairs'])
        high_corr_pairs = sum(1 for p in cd['pairs'] if abs(p['corr']) > 0.7)
        neg_corr_pairs = sum(1 for p in cd['pairs'] if p['corr'] < 0)
        moderate_pairs = sum(1 for p in cd['pairs'] if 0.3 < abs(p['corr']) <= 0.7)
        low_corr_pairs = sum(1 for p in cd['pairs'] if abs(p['corr']) <= 0.3)
        median_corr = float(np.median([p['corr'] for p in cd['pairs']])) if cd['pairs'] else 0
        std_corr = float(np.std([p['corr'] for p in cd['pairs']])) if cd['pairs'] else 0
        # Diversification quality rating
        if cd['avg_corr'] < 0.2:
            div_quality = "EXCELLENT"
            div_color = "#00ff9d"
        elif cd['avg_corr'] < 0.4:
            div_quality = "GOOD"
            div_color = "#00ff9d"
        elif cd['avg_corr'] < 0.6:
            div_quality = "MODERATE"
            div_color = "#ffd700"
        else:
            div_quality = "POOR"
            div_color = "#ff3366"

        if not cd['pairs']:
            tbl = ft.Text("Need 2+ assets for correlation analysis.", size=14, color="#aaaaaa")
        else:
            rows = []
            for p in cd['pairs']:
                c_color = "#ff3366" if p['corr'] > 0.7 else "#ffd700" if p['corr'] > 0.3 else "#00ff9d" if p['corr'] > -0.3 else "#00bfff"
                rows.append(ft.DataRow(cells=[
                    ft.DataCell(ft.Text(p['a'], color="#ffffff")),
                    ft.DataCell(ft.Text(p['b'], color="#ffffff")),
                    ft.DataCell(ft.Text(f"{p['corr']:.3f}", color=c_color, weight=ft.FontWeight.BOLD)),
                ]))
            tbl = ft.DataTable(
                columns=[ft.DataColumn(ft.Text("Asset A", color="#00ff9d")), ft.DataColumn(ft.Text("Asset B", color="#00ff9d")),
                         ft.DataColumn(ft.Text("Correlation", color="#00ff9d"))],
                rows=rows, heading_row_color="#1a1a2e",
            )

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=10)
        col.controls.append(ft.Text("CORRELATION DEEP-DIVE", size=22, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(ft.Text("Pairwise correlations — lower = better diversification", size=12, color="#aaaaaa"))
        col.controls.append(ft.Row([
            _kpi("Avg Corr", f"{cd['avg_corr']:.3f}" if cd['avg_corr'] != 0 else "N/A"),
            _kpi("Median Corr", f"{median_corr:.3f}" if median_corr != 0 else "N/A", "#ffd700"),
            _kpi("Diversification", div_quality, div_color),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi("Most Correlated", f"{most[0]}/{most[1]}: {most[2]:.2f}" if most[0] != "N/A" else "N/A", "#ff3366"),
            _kpi("Least Correlated", f"{least[0]}/{least[1]}: {least[2]:.2f}" if least[0] != "N/A" else "N/A", "#00ff9d"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("CORRELATION DISTRIBUTION", size=15, weight=ft.FontWeight.BOLD, color="#9966ff"))
        col.controls.append(ft.Row([
            _kpi_sm("Total Pairs", str(n_pairs), "#00bfff"),
            _kpi_sm("High (>0.7)", str(high_corr_pairs), "#ff3366"),
            _kpi_sm("Moderate", str(moderate_pairs), "#ffd700"),
            _kpi_sm("Low (<0.3)", str(low_corr_pairs), "#00ff9d"),
            _kpi_sm("Negative", str(neg_corr_pairs), "#00bfff"),
            _kpi_sm("Corr Std Dev", f"{std_corr:.3f}", "#aaaaaa"),
        ], spacing=4))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("ALL PAIRWISE CORRELATIONS", size=15, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(tbl)
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(_chart_image_expandable(data.chart_correlation_matrix()))
        return _card(col)

    def health_score_tab():
        hs = data.portfolio_health_score()
        d = hs['details']
        score = hs['score']
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(value, size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        def _bar(label, pts, max_pts, raw_val, color="#00ff9d"):
            pct = pts / max_pts if max_pts > 0 else 0
            pct_score = pct * 100
            score_color = "#00ff9d" if pct >= 0.7 else "#ffd700" if pct >= 0.4 else "#ff3366"
            return ft.Row([
                ft.Text(label, size=12, color="#aaaaaa", width=110),
                ft.ProgressBar(value=pct, color=color, bgcolor="#1a1a2e", expand=True),
                ft.Text(f"{pts}/{max_pts}", size=11, color="#ffffff", width=45),
                ft.Text(f"({pct_score:.0f}%)", size=10, color=score_color, width=40),
                ft.Text(raw_val, size=10, color="#888888", width=70),
            ], spacing=6)
        # Grade interpretation
        if score >= 80:
            grade_desc = "Excellent — portfolio is well-optimized across all dimensions"
            grade_color = "#00ff9d"
        elif score >= 65:
            grade_desc = "Good — solid fundamentals with room for minor improvements"
            grade_color = "#00ff9d"
        elif score >= 50:
            grade_desc = "Fair — some risk factors need attention"
            grade_color = "#ffd700"
        elif score >= 35:
            grade_desc = "Below Average — significant weaknesses present"
            grade_color = "#ff9900"
        else:
            grade_desc = "Poor — portfolio needs substantial restructuring"
            grade_color = "#ff3366"
        # Find weakest components for improvement tips
        components = [
            ("Sharpe Ratio", d['sharpe_pts'], 20, "Improve risk-adjusted returns"),
            ("Sortino Ratio", d['sortino_pts'], 15, "Reduce downside volatility"),
            ("Low Volatility", d['vol_pts'], 15, "Diversify to reduce overall vol"),
            ("Low Drawdown", d['dd_pts'], 15, "Add hedging or reduce position sizes"),
            ("Profit Factor", d['pf_pts'], 15, "Cut losers faster, let winners run"),
            ("Diversification", d['div_pts'], 10, "Add uncorrelated assets"),
            ("Win Streak", d['streak_pts'], 10, "Improve trade timing/selection"),
        ]
        weakest = sorted(components, key=lambda x: x[1] / x[2] if x[2] > 0 else 0)[:3]

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=8)
        col.controls.append(ft.Text("PORTFOLIO HEALTH SCORE", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text("Composite score from 7 weighted components (100 max)", size=12, color="#aaaaaa"))
        col.controls.append(ft.Row([
            _chart_image(data.chart_health_gauge(score)),
            ft.Column([
                ft.Text(f"Grade: {hs['grade']}", size=28, weight=ft.FontWeight.BOLD, color=grade_color),
                ft.Text(f"Score: {score}/100", size=18, color=grade_color),
                ft.Text(grade_desc, size=11, color="#aaaaaa", italic=True),
                ft.Divider(height=1, color="#222222"),
                ft.Text(f"Sharpe: {d['sharpe']:.2f}  |  Sortino: {d['sortino']:.2f}", size=12, color="#aaaaaa"),
                ft.Text(f"Vol: {d['vol']:.1%}  |  Max DD: {d['max_dd']:.1%}  |  PF: {d['profit_factor']:.2f}", size=12, color="#aaaaaa"),
            ], spacing=4, expand=True),
        ], spacing=10))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("UNDERLYING METRICS", size=14, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(ft.Row([
            _kpi("Sharpe", f"{d['sharpe']:.2f}", "#00ff9d" if d['sharpe'] > 1 else "#ffd700" if d['sharpe'] > 0 else "#ff3366"),
            _kpi("Sortino", f"{d['sortino']:.2f}", "#00ff9d" if d['sortino'] > 1 else "#ffd700" if d['sortino'] > 0 else "#ff3366"),
            _kpi("Ann. Vol", f"{d['vol']:.1%}", "#00ff9d" if d['vol'] < 0.15 else "#ffd700" if d['vol'] < 0.25 else "#ff3366"),
            _kpi("Max DD", f"{d['max_dd']:.1%}", "#00ff9d" if d['max_dd'] > -0.1 else "#ffd700" if d['max_dd'] > -0.2 else "#ff3366"),
            _kpi("Profit Factor", f"{d['profit_factor']:.2f}", "#00ff9d" if d['profit_factor'] > 1.5 else "#ffd700" if d['profit_factor'] > 1 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("SCORE BREAKDOWN (with raw values)", size=14, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(_bar("Sharpe", d['sharpe_pts'], 20, f"({d['sharpe']:.2f})", "#00ff9d"))
        col.controls.append(_bar("Sortino", d['sortino_pts'], 15, f"({d['sortino']:.2f})", "#00ff9d"))
        col.controls.append(_bar("Low Vol", d['vol_pts'], 15, f"({d['vol']:.1%})", "#00bfff"))
        col.controls.append(_bar("Low DD", d['dd_pts'], 15, f"({d['max_dd']:.1%})", "#ffd700"))
        col.controls.append(_bar("Profit Factor", d['pf_pts'], 15, f"({d['profit_factor']:.2f})", "#ff9900"))
        col.controls.append(_bar("Diversification", d['div_pts'], 10, "", "#9966ff"))
        col.controls.append(_bar("Win Streak", d['streak_pts'], 10, "", "#00ff9d"))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("TOP 3 IMPROVEMENT AREAS", size=14, weight=ft.FontWeight.BOLD, color="#ff9900"))
        for i, (name, pts, max_pts, tip) in enumerate(weakest):
            pct = pts / max_pts * 100 if max_pts > 0 else 0
            col.controls.append(ft.Container(
                content=ft.Row([
                    ft.Text(f"{i+1}.", size=14, weight=ft.FontWeight.BOLD, color="#ff9900", width=20),
                    ft.Text(f"{name} ({pct:.0f}%)", size=12, color="#ffffff", width=140),
                    ft.Text(tip, size=11, color="#aaaaaa"),
                ], spacing=6),
                bgcolor="#1a1a2e", padding=8, border_radius=8,
            ))
        return _card(col)

    def risk_returns_tab():
        ra = data.risk_adjusted_returns()
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(value, size=16, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=10, border_radius=10, expand=True)
        def _kpi_sm(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(value, size=13, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=6, border_radius=8, expand=True)
        def _fmt(v, fmt=".2f"):
            if v == 0: return "N/A"
            return f"{v:{fmt}}"
        # Extra computed risk metrics
        tail_ratio_val = 0
        downside_dev = 0
        avg_win = 0
        avg_loss = 0
        payoff = 0
        if not rs.empty and len(rs) > 10:
            p95 = float(np.percentile(rs, 95))
            p5 = float(np.percentile(rs, 5))
            tail_ratio_val = abs(p95 / p5) if p5 != 0 else 0
            downside_dev = float(rs[rs < 0].std() * np.sqrt(252)) if (rs < 0).any() else 0
            avg_win = float(rs[rs > 0].mean()) if (rs > 0).any() else 0
            avg_loss = float(rs[rs < 0].mean()) if (rs < 0).any() else 0
            payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=8)
        col.controls.append(ft.Text("RISK-ADJUSTED RETURNS", size=22, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Text("Complete risk-return profile including CAPM, tail risk, and trading edge metrics", size=12, color="#aaaaaa"))
        col.controls.append(ft.Text("RETURN & VOLATILITY", size=14, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Row([
            _kpi("Ann. Return", f"{ra['ann_return']:.1%}" if ra['ann_return'] != 0 else "N/A", "#00ff9d" if ra['ann_return'] > 0 else "#ff3366"),
            _kpi("Ann. Volatility", f"{ra['ann_vol']:.1%}" if ra['ann_vol'] != 0 else "N/A", "#ff3366"),
            _kpi("Downside Dev", f"{downside_dev:.1%}" if downside_dev else "N/A", "#ff9900"),
            _kpi("Max DD", f"{ra['max_dd']:.1%}" if ra['max_dd'] != 0 else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#222222"))
        col.controls.append(ft.Text("RISK-ADJUSTED RATIOS", size=14, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(ft.Row([
            _kpi("Sharpe", _fmt(ra['sharpe']), "#00ff9d" if ra['sharpe'] > 0 else "#ff3366"),
            _kpi("Sortino", _fmt(ra['sortino']), "#00ff9d" if ra['sortino'] > 0 else "#ff3366"),
            _kpi("Calmar", _fmt(ra['calmar']), "#00ff9d" if ra['calmar'] > 0 else "#ff3366"),
            _kpi("Profit Factor", _fmt(ra['profit_factor']), "#00ff9d" if ra['profit_factor'] > 1 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#222222"))
        col.controls.append(ft.Text("TAIL RISK", size=14, weight=ft.FontWeight.BOLD, color="#ff3366"))
        col.controls.append(ft.Row([
            _kpi("VaR 95%", f"{ra['var_95']:.2%}" if ra['var_95'] != 0 else "N/A", "#ff3366"),
            _kpi("Tail Ratio", f"{tail_ratio_val:.2f}" if tail_ratio_val else "N/A", "#00ff9d" if tail_ratio_val > 1 else "#ff3366"),
            _kpi("Avg Win", f"{avg_win:.2%}" if avg_win else "N/A", "#00ff9d"),
            _kpi("Avg Loss", f"{avg_loss:.2%}" if avg_loss else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi_sm("Payoff Ratio", f"{payoff:.2f}" if payoff else "N/A", "#00ff9d" if payoff > 1 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#222222"))
        col.controls.append(ft.Text("CAPM METRICS", size=14, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Row([
            _kpi("Beta (vs SPY)", _fmt(ra['beta']), "#ffd700"),
            _kpi("Alpha (CAPM)", f"{ra['alpha']:.2%}" if ra['alpha'] != 0 else "N/A", "#00ff9d" if ra['alpha'] > 0 else "#ff3366"),
            _kpi("Treynor", _fmt(ra['treynor']), "#00ff9d" if ra['treynor'] > 0 else "#ff3366"),
            _kpi("Info Ratio", _fmt(ra['info_ratio']), "#00ff9d" if ra['info_ratio'] > 0 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Text("Beta = market sensitivity. Alpha = excess return vs CAPM. Treynor = return per unit systematic risk. Tail Ratio > 1 = fatter right tail (good).", size=10, color="#666666", italic=True))
        return _card(col)

    def streaks_tab():
        wl = data.win_loss_streaks()
        rec = data.recovery_time()
        s = data.portfolio_summary_stats()
        pf_val = data.profit_factor()
        ra = data.risk_adjusted_returns()
        rs = data.returns_series
        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=10, color="#aaaaaa"), ft.Text(str(value), size=18, weight=ft.FontWeight.BOLD, color=color)], spacing=2), bgcolor="#1a1a2e", padding=12, border_radius=10, expand=True)
        def _kpi_sm(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(str(value), size=14, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=8, border_radius=8, expand=True)
        pos = s.get("positive_days", 0)
        neg = s.get("negative_days", 0)
        skew = s.get("skewness", 0)
        kurt = s.get("kurtosis", 0)
        vol = s.get("ann_volatility", 0)
        max_dd = s.get("max_drawdown", 0)
        var95 = s.get("var_95", 0)
        cvar95 = s.get("cvar_95", 0)
        # Compute extra stats from returns series
        avg_win = float(rs[rs > 0].mean()) if not rs.empty and (rs > 0).any() else 0
        avg_loss = float(rs[rs < 0].mean()) if not rs.empty and (rs < 0).any() else 0
        max_gain = float(rs.max()) if not rs.empty else 0
        max_loss = float(rs.min()) if not rs.empty else 0
        avg_daily = float(rs.mean()) if not rs.empty else 0
        std_daily = float(rs.std()) if not rs.empty else 0
        total_days = len(rs)
        payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        expectancy = (pos / max(pos + neg, 1)) * avg_win + (neg / max(pos + neg, 1)) * avg_loss if (pos + neg) > 0 else 0
        # Risk of ruin approximation
        wr = pos / max(pos + neg, 1) if (pos + neg) > 0 else 0
        risk_of_ruin = ((1 - wr) / wr) ** 10 if wr > 0 and wr < 1 else (1.0 if wr == 0 else 0.0)

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=8)
        col.controls.append(ft.Text("WIN/LOSS STREAKS & STATS", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text("Complete trading day performance, streak analysis, and risk metrics", size=12, color="#aaaaaa"))

        col.controls.append(ft.Text("STREAK ANALYSIS", size=15, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Row([
            _kpi("Longest Win", f"{wl['longest_win']}d" if wl['longest_win'] > 0 else "N/A", "#00ff9d"),
            _kpi("Longest Loss", f"{wl['longest_loss']}d" if wl['longest_loss'] > 0 else "N/A", "#ff3366"),
            _kpi("Current", f"{wl['current_streak']}d ({wl['current_type']})" if wl['current_type'] != "N/A" else "N/A", "#00ff9d" if wl['current_type'] == "win" else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi("Positive Days", str(pos) if pos > 0 else "N/A", "#00ff9d"),
            _kpi("Negative Days", str(neg) if neg > 0 else "N/A", "#ff3366"),
            _kpi("Win Rate", f"{pos/(pos+neg):.1%}" if (pos + neg) > 0 else "N/A", "#00ff9d" if pos > neg else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))

        col.controls.append(ft.Text("TRADE STATISTICS", size=15, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(ft.Row([
            _kpi("Avg Win", f"{avg_win:.2%}" if avg_win else "N/A", "#00ff9d"),
            _kpi("Avg Loss", f"{avg_loss:.2%}" if avg_loss else "N/A", "#ff3366"),
            _kpi("Payoff Ratio", f"{payoff:.2f}" if payoff else "N/A", "#00ff9d" if payoff > 1 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi("Best Day", f"{max_gain:.2%}" if max_gain else "N/A", "#00ff9d"),
            _kpi("Worst Day", f"{max_loss:.2%}" if max_loss else "N/A", "#ff3366"),
            _kpi("Profit Factor", f"{pf_val:.2f}" if pf_val else "N/A", "#00ff9d" if pf_val > 1 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))

        col.controls.append(ft.Text("EXPECTANCY & RISK", size=15, weight=ft.FontWeight.BOLD, color="#ff9900"))
        col.controls.append(ft.Row([
            _kpi("Expectancy", f"{expectancy:.4f}" if expectancy else "N/A", "#00ff9d" if expectancy > 0 else "#ff3366"),
            _kpi("Risk of Ruin", f"{risk_of_ruin:.2%}", "#ff3366" if risk_of_ruin > 0.1 else "#00ff9d"),
            _kpi("Avg Daily", f"{avg_daily:.4f}" if avg_daily else "N/A", "#00ff9d" if avg_daily > 0 else "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi("Daily Std Dev", f"{std_daily:.4f}" if std_daily else "N/A", "#ffd700"),
            _kpi("VaR 95%", f"{var95:.2%}" if var95 else "N/A", "#ff3366"),
            _kpi("CVaR 95%", f"{cvar95:.2%}" if cvar95 else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Row([
            _kpi_sm("Total Trading Days", str(total_days) if total_days else "N/A", "#00bfff"),
            _kpi_sm("Ann. Volatility", f"{vol:.1%}" if vol else "N/A", "#ff3366"),
            _kpi_sm("Max Drawdown", f"{max_dd:.1%}" if max_dd else "N/A", "#ff3366"),
            _kpi_sm("Beta (SPY)", f"{ra.get('beta', 0):.2f}" if ra.get('beta') else "N/A", "#ffd700"),
        ], spacing=4))
        col.controls.append(ft.Divider(height=1, color="#333333"))

        col.controls.append(ft.Text("DRAWDOWN RECOVERY", size=15, weight=ft.FontWeight.BOLD, color="#ff3366"))
        col.controls.append(ft.Row([
            _kpi("Max Recovery", f"{rec['max_recovery_days']}d" if rec['max_recovery_days'] > 0 else "N/A"),
            _kpi("Avg Recovery", f"{rec.get('avg_recovery_days', 0):.0f}d" if rec.get('avg_recovery_days', 0) > 0 else "N/A", "#ffd700"),
            _kpi("In Drawdown?", "YES" if rec['currently_in_drawdown'] else "NO", "#ff3366" if rec['currently_in_drawdown'] else "#00ff9d"),
            _kpi("Current DD Days", f"{rec['current_dd_days']}d" if rec['current_dd_days'] > 0 else "N/A", "#ff3366"),
        ], spacing=6))
        col.controls.append(ft.Divider(height=1, color="#333333"))

        col.controls.append(ft.Text("DISTRIBUTION", size=15, weight=ft.FontWeight.BOLD, color="#9966ff"))
        col.controls.append(ft.Row([
            _kpi("Skewness", f"{skew:.3f}" if skew != 0 else "N/A", "#00ff9d" if skew > 0 else "#ff3366"),
            _kpi("Kurtosis", f"{kurt:.3f}" if kurt != 0 else "N/A", "#ffd700"),
        ], spacing=6))
        col.controls.append(ft.Text("Negative skew = more left-tail risk. High kurtosis = fat tails. Payoff > 1 = wins bigger than losses. Expectancy > 0 = positive edge.", size=10, color="#666666", italic=True))
        return _card(col)

    # ====================== PROFIT CHARTS TAB ======================
    def profit_charts_tab():
        pnl_state = {'mode': '$', 'start': 0, 'end': len(data.returns_series) if not data.returns_series.empty else 0}
        max_points = pnl_state['end']
        rs = data.returns_series

        def _kpi(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(value, size=14, weight=ft.FontWeight.BOLD, color=color)], spacing=1), bgcolor="#1a1a2e", padding=8, border_radius=8, expand=True)

        # Compute P&L summary stats
        pnl_kpis = []
        if not rs.empty and len(rs) > 1:
            _stats = data.portfolio_summary_stats()
            total_val = _stats.get('total_value', 0)
            cost_basis = _stats.get('total_cost_basis', 0)  # was 'total_cost' — key never existed, hid Total P&L
            total_pnl = _stats.get('total_gain_loss', 0)
            avg_daily = float(rs.mean())
            std_daily = float(rs.std())
            best_day = float(rs.max())
            worst_day = float(rs.min())
            pos_days = int((rs > 0).sum())
            neg_days = int((rs < 0).sum())
            total_days = len(rs)
            win_pct = pos_days / total_days * 100 if total_days else 0
            # Weekly returns
            try:
                weekly_rs = rs.resample('W').apply(lambda x: (1 + x).prod() - 1)
                avg_weekly = float(weekly_rs.mean()) if len(weekly_rs) > 0 else 0
                best_week = float(weekly_rs.max()) if len(weekly_rs) > 0 else 0
                worst_week = float(weekly_rs.min()) if len(weekly_rs) > 0 else 0
                n_weeks = len(weekly_rs)
            except Exception:
                avg_weekly = best_week = worst_week = 0
                n_weeks = 0

            pnl_kpis = [
                ft.Text("P&L SUMMARY", size=14, weight=ft.FontWeight.BOLD, color="#00bfff"),
                ft.Row([
                    _kpi("Total P&L", f"${total_pnl:,.0f}" if total_pnl else "N/A", "#00ff9d" if total_pnl >= 0 else "#ff3366"),
                    _kpi("Avg Daily", f"{avg_daily:.3%}", "#00ff9d" if avg_daily >= 0 else "#ff3366"),
                    _kpi("Daily Std Dev", f"{std_daily:.3%}", "#ff9900"),
                    _kpi("Best Day", f"{best_day:.2%}", "#00ff9d"),
                    _kpi("Worst Day", f"{worst_day:.2%}", "#ff3366"),
                ], spacing=4),
                ft.Row([
                    _kpi("Win Days", str(pos_days), "#00ff9d"),
                    _kpi("Loss Days", str(neg_days), "#ff3366"),
                    _kpi("Win %", f"{win_pct:.1f}%", "#00ff9d" if win_pct >= 50 else "#ff3366"),
                    _kpi("Avg Weekly", f"{avg_weekly:.2%}" if n_weeks else "N/A", "#00ff9d" if avg_weekly >= 0 else "#ff3366"),
                    _kpi("Best Week", f"{best_week:.2%}" if n_weeks else "N/A", "#00ff9d"),
                    _kpi("Worst Week", f"{worst_week:.2%}" if n_weeks else "N/A", "#ff3366"),
                ], spacing=4),
                ft.Divider(height=1, color="#333333"),
            ]

        pnl_state['cumulative'] = False
        pnl_state['style'] = 'bar'
        pnl_state['avg'] = False

        daily_chart_container = ft.Container(
            content=_chart_image(data.chart_daily_profit(mode='$')),
            padding=0,
        )

        def _rebuild_pnl():
            daily_chart_container.content = _chart_image(
                data.chart_daily_profit(mode=pnl_state['mode'], start_idx=pnl_state['start'],
                                         end_idx=pnl_state['end'], cumulative=pnl_state['cumulative'],
                                         chart_style=pnl_state['style'], show_avg=pnl_state['avg'])
            )
            page.update()

        def on_mode_change(e):
            pnl_state['mode'] = e.control.value
            _rebuild_pnl()

        def on_range_change(e):
            pnl_state['start'] = int(e.control.start_value)
            pnl_state['end'] = int(e.control.end_value)
            _rebuild_pnl()

        def _pnl_tog(key):
            def handler(e):
                pnl_state[key] = e.control.value
                _rebuild_pnl()
            return handler

        def _pnl_style(e):
            pnl_state['style'] = e.control.value
            _rebuild_pnl()

        mode_dropdown = ft.Dropdown(
            value="$", width=100,
            options=[ft.dropdown.Option("$", "Dollar ($)"), ft.dropdown.Option("%", "Percent (%)")],
            on_select=on_mode_change,
            border_color="#00ff9d", color="#ffffff", bgcolor="#1a1a2e",
        )

        range_slider = ft.RangeSlider(
            min=0, max=max(max_points, 1), start_value=0, end_value=max(max_points, 1),
            divisions=max(max_points, 1),
            active_color="#00ff9d", inactive_color="#333333",
            on_change=on_range_change,
        ) if max_points > 0 else ft.Text("No data for range slider", size=12, color="#888888")

        pnl_toggles = ft.Row([
            ft.Text("Style:", size=11, color="#aaaaaa"),
            ft.Dropdown(value="bar", width=90, options=[
                ft.dropdown.Option("bar", "Bar"), ft.dropdown.Option("line", "Line"),
                ft.dropdown.Option("area", "Area"),
            ], on_select=_pnl_style, border_color="#00ff9d", color="#ffffff", bgcolor="#1a1a2e"),
            ft.Switch(label="Cumulative", value=False, active_color="#00bfff",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_pnl_tog('cumulative')),
            ft.Switch(label="Show Average", value=False, active_color="#ffd700",
                      label_text_style=ft.TextStyle(size=11, color="#aaaaaa"), on_change=_pnl_tog('avg')),
        ], spacing=8, scroll=ft.ScrollMode.AUTO)

        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=8)
        col.controls.append(ft.Text("PROFIT / LOSS CHARTS", size=20, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text("Daily, weekly, and rolling weekly profit/loss with summary statistics", size=12, color="#888888"))
        for kpi in pnl_kpis:
            col.controls.append(kpi)
        col.controls.append(ft.Text("DAILY PROFIT / LOSS", size=15, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Row([
            ft.Text("Display:", size=12, color="#aaaaaa"),
            mode_dropdown,
            ft.Text("Date Range:", size=12, color="#aaaaaa"),
        ], spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER))
        col.controls.append(pnl_toggles)
        col.controls.append(range_slider)
        col.controls.append(daily_chart_container)
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("WEEKLY PROFIT / LOSS", size=15, weight=ft.FontWeight.BOLD, color="#ffd700"))
        col.controls.append(_chart_image(data.chart_weekly_profit()))
        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("ROLLING 5-DAY (WEEKLY) PROFIT", size=15, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(_chart_image(data.chart_rolling_weekly_profit()))
        return _card(col)

    # ====================== PROGRESSION TAB (Investment Growth Analysis) ======================
    def progression_tab():
        result_col = ft.Column(spacing=8, scroll=ft.ScrollMode.AUTO, expand=True)

        def _k(label, value, color="#ffd700"):
            return ft.Container(content=ft.Column([ft.Text(label, size=9, color="#aaaaaa"), ft.Text(str(value), size=15, weight=ft.FontWeight.BOLD, color=color)], spacing=1, horizontal_alignment=ft.CrossAxisAlignment.CENTER), bgcolor="#1a1a2e", padding=8, border_radius=8, expand=True)

        def _section_title(text, color="#ffd700"):
            return ft.Text(text, size=16, weight=ft.FontWeight.BOLD, color=color)

        def _bar(label, pct, color="#00ff9d", width=300):
            bar_w = max(min(pct, 100), 0) * (width / 100)
            return ft.Row([
                ft.Text(label, size=11, color="#ffffff", width=140),
                ft.Container(width=bar_w, height=14, bgcolor=color, border_radius=4),
                ft.Text(f"{pct:.1f}%", size=11, color=color, width=60),
            ], spacing=6)

        # =================== GATHER ALL DATA ===================
        s = data.portfolio_summary_stats()
        holdings = data.holdings_with_weights()
        hp = data.holding_period_analysis()
        tf = data.trade_frequency_analysis()
        wl = data.win_loss_streaks()
        pf_val = data.profit_factor()
        dow = data.day_of_week_returns()
        season = data.monthly_seasonality()
        bw = data.best_worst_periods()
        rec = data.recovery_time()
        ra = data.risk_adjusted_returns()
        rs = data.returns_series

        total_val = s.get('total_value', 0)
        total_gl = s.get('total_gain_loss', 0)
        total_cb = s.get('total_cost_basis', 0)
        ann_ret = s.get('ann_return', 0)
        ann_vol = s.get('ann_volatility', 0)
        sharpe = s.get('sharpe', 0)
        sortino = s.get('sortino', 0)
        calmar = s.get('calmar', 0)
        max_dd = s.get('max_drawdown', 0)
        win_rate = s.get('win_rate', 0)
        n_hold = s.get('num_holdings', 0)
        total_pct = s.get('total_gain_pct', 0)
        var95 = s.get('var_95', 0)
        cvar95 = s.get('cvar_95', 0)
        beta = ra.get('beta', 0)
        alpha = ra.get('alpha', 0)
        treynor = ra.get('treynor', 0)
        info_ratio = ra.get('info_ratio', 0)
        # Extra computed metrics
        avg_win = float(rs[rs > 0].mean()) if not rs.empty and (rs > 0).any() else 0
        avg_loss = float(rs[rs < 0].mean()) if not rs.empty and (rs < 0).any() else 0
        payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        expectancy = (s.get('positive_days', 0) / max(s.get('positive_days', 0) + s.get('negative_days', 0), 1)) * avg_win + (s.get('negative_days', 0) / max(s.get('positive_days', 0) + s.get('negative_days', 0), 1)) * avg_loss if (s.get('positive_days', 0) + s.get('negative_days', 0)) > 0 else 0
        tail_ratio_val = 0
        downside_dev = 0
        if not rs.empty and len(rs) > 10:
            p95 = float(np.percentile(rs, 95))
            p5 = float(np.percentile(rs, 5))
            tail_ratio_val = abs(p95 / p5) if p5 != 0 else 0
            downside_dev = float(rs[rs < 0].std() * np.sqrt(252)) if (rs < 0).any() else 0

        # =================== 1. JOURNEY OVERVIEW ===================
        result_col.controls.append(_section_title("YOUR INVESTMENT JOURNEY", "#00ff9d"))
        journey_days = hp.get('days', 0)
        journey_years = hp.get('years', 0)
        first_date = hp.get('first', 'N/A')
        last_date = hp.get('last', 'N/A')
        total_trades = tf.get('total', 0)

        gl_color = "#00ff9d" if total_gl >= 0 else "#ff3366"
        result_col.controls.append(ft.Row([
            _k("Journey Start", first_date, "#00bfff"),
            _k("Latest Activity", last_date, "#00bfff"),
            _k("Duration", f"{journey_years} yrs ({journey_days:,}d)", "#ffd700"),
            _k("Total Trades", f"{total_trades:,}", "#9966ff"),
        ], spacing=4))
        result_col.controls.append(ft.Row([
            _k("Total Invested", f"${total_cb:,.0f}", "#aaaaaa"),
            _k("Current Value", f"${total_val:,.0f}", "#00ff9d"),
            _k("Total Gain/Loss", f"${total_gl:,.0f}", gl_color),
            _k("Total Return", f"{total_pct:.1f}%", gl_color),
        ], spacing=4))
        result_col.controls.append(ft.Row([
            _k("Holdings", str(n_hold), "#ffd700"),
            _k("Ann. Return", f"{ann_ret:.1%}", "#00ff9d" if ann_ret > 0 else "#ff3366"),
            _k("Volatility", f"{ann_vol:.1%}", "#ff9900"),
            _k("Sharpe Ratio", f"{sharpe:.2f}", "#00ff9d" if sharpe > 1 else "#ffd700" if sharpe > 0 else "#ff3366"),
        ], spacing=4))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 1b. COMPREHENSIVE RISK METRICS ===================
        result_col.controls.append(_section_title("COMPREHENSIVE RISK METRICS", "#ff3366"))
        result_col.controls.append(ft.Row([
            _k("Sortino", f"{sortino:.2f}", "#00ff9d" if sortino > 0 else "#ff3366"),
            _k("Calmar", f"{calmar:.2f}", "#00ff9d" if calmar > 0 else "#ff3366"),
            _k("Max DD", f"{max_dd:.1%}", "#ff3366"),
            _k("VaR 95%", f"{var95:.2%}" if var95 else "N/A", "#ff3366"),
            _k("CVaR 95%", f"{cvar95:.2%}" if cvar95 else "N/A", "#ff3366"),
        ], spacing=4))
        result_col.controls.append(ft.Row([
            _k("Beta (SPY)", f"{beta:.2f}" if beta else "N/A", "#ffd700"),
            _k("Alpha (CAPM)", f"{alpha:.2%}" if alpha else "N/A", "#00ff9d" if alpha > 0 else "#ff3366"),
            _k("Treynor", f"{treynor:.2f}" if treynor else "N/A", "#00ff9d" if treynor > 0 else "#ff3366"),
            _k("Info Ratio", f"{info_ratio:.2f}" if info_ratio else "N/A", "#00ff9d" if info_ratio > 0 else "#ff3366"),
            _k("Tail Ratio", f"{tail_ratio_val:.2f}" if tail_ratio_val else "N/A", "#00ff9d" if tail_ratio_val > 1 else "#ff3366"),
        ], spacing=4))
        result_col.controls.append(ft.Row([
            _k("Profit Factor", f"{pf_val:.2f}" if pf_val else "N/A", "#00ff9d" if isinstance(pf_val, (int, float)) and pf_val > 1 else "#ff3366"),
            _k("Win Rate", f"{win_rate:.0%}", "#00ff9d" if win_rate > 0.5 else "#ff3366"),
            _k("Payoff Ratio", f"{payoff:.2f}" if payoff else "N/A", "#00ff9d" if payoff > 1 else "#ff3366"),
            _k("Expectancy", f"{expectancy:.4f}" if expectancy else "N/A", "#00ff9d" if expectancy > 0 else "#ff3366"),
            _k("Downside Dev", f"{downside_dev:.1%}" if downside_dev else "N/A", "#ff9900"),
        ], spacing=4))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 2. EQUITY GROWTH CHART ===================
        result_col.controls.append(_section_title("PORTFOLIO EQUITY CURVE", "#00ff9d"))
        eq_chart = data.chart_equity_curve()
        result_col.controls.append(_chart_image(eq_chart))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 3. DRAWDOWN CHART ===================
        result_col.controls.append(_section_title("DRAWDOWN HISTORY", "#ff3366"))
        dd_chart = data.chart_drawdown()
        result_col.controls.append(_chart_image(dd_chart))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 4. MILESTONE TRACKER ===================
        result_col.controls.append(_section_title("WEALTH MILESTONES", "#ffd700"))
        milestones = [1000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 5000000, 10000000]
        for m in milestones:
            if m > total_val * 5 and m > total_cb * 5:
                continue  # skip unreachable milestones
            reached = total_val >= m
            if reached:
                icon = ft.Icon(ft.Icons.CHECK_CIRCLE, color="#00ff9d", size=18)
                label_color = "#00ff9d"
                status = "ACHIEVED"
            elif total_val >= m * 0.5:
                icon = ft.Icon(ft.Icons.TIMELAPSE, color="#ffd700", size=18)
                label_color = "#ffd700"
                pct_to = total_val / m * 100
                status = f"{pct_to:.0f}% there"
            else:
                icon = ft.Icon(ft.Icons.RADIO_BUTTON_UNCHECKED, color="#444444", size=18)
                label_color = "#666666"
                pct_to = total_val / m * 100
                status = f"{pct_to:.1f}%"
            result_col.controls.append(ft.Row([
                icon,
                ft.Text(f"${m:,.0f}", size=13, color=label_color, width=120, weight=ft.FontWeight.BOLD),
                ft.Container(
                    width=max(min(total_val / m, 1.0), 0) * 200,
                    height=10, bgcolor=label_color, border_radius=4,
                ),
                ft.Text(status, size=11, color=label_color),
            ], spacing=8))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 5. PER-ASSET GROWTH BREAKDOWN ===================
        result_col.controls.append(_section_title("ASSET-BY-ASSET GROWTH", "#00bfff"))
        if holdings:
            # Header
            result_col.controls.append(ft.Row([
                ft.Text("Symbol", size=10, color="#aaaaaa", width=70),
                ft.Text("Value", size=10, color="#aaaaaa", width=100),
                ft.Text("Cost", size=10, color="#aaaaaa", width=100),
                ft.Text("Gain/Loss", size=10, color="#aaaaaa", width=100),
                ft.Text("Return%", size=10, color="#aaaaaa", width=70),
                ft.Text("Weight", size=10, color="#aaaaaa", width=60),
                ft.Text("Growth Bar", size=10, color="#aaaaaa", expand=True),
            ], spacing=4))
            for h in holdings[:30]:  # top 30
                sym = h['symbol']
                mv = h['market_value']
                cb = h['cost_basis']
                gl = h['gain_loss']
                gl_pct = h['gain_loss_pct']
                wt = h['weight']
                gc = "#00ff9d" if gl >= 0 else "#ff3366"
                bar_w = max(min(abs(gl_pct) * 1.5, 200), 3)
                result_col.controls.append(ft.Row([
                    ft.Text(sym, size=12, color="#ffffff", width=70, weight=ft.FontWeight.BOLD),
                    ft.Text(f"${mv:,.0f}", size=11, color="#ffffff", width=100),
                    ft.Text(f"${cb:,.0f}", size=11, color="#aaaaaa", width=100),
                    ft.Text(f"${gl:,.0f}", size=11, color=gc, width=100),
                    ft.Text(f"{gl_pct:.1f}%", size=11, color=gc, width=70),
                    ft.Text(f"{wt:.1f}%", size=11, color="#ffd700", width=60),
                    ft.Container(width=bar_w, height=10, bgcolor=gc, border_radius=3),
                ], spacing=4))
        else:
            result_col.controls.append(ft.Text("Import data to see per-asset growth.", size=13, color="#888888"))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 6. MONTHLY RETURNS HEATMAP CHART ===================
        result_col.controls.append(_section_title("MONTHLY RETURNS HEATMAP", "#ffd700"))
        hm_chart = data.chart_monthly_heatmap()
        result_col.controls.append(_chart_image(hm_chart))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 7. INVESTMENT SKILL METRICS ===================
        result_col.controls.append(_section_title("INVESTOR SKILL SCORECARD", "#9966ff"))

        # Compute scores
        win_score = min(win_rate * 100, 100)
        sharpe_score = min(max(sharpe * 25, 0), 100)
        sortino_score = min(max(sortino * 20, 0), 100)
        dd_score = max(100 - abs(max_dd) * 200, 0)
        pf_score = min(max(pf_val * 20, 0), 100) if isinstance(pf_val, (int, float)) else 50
        consistency = min(max((1 - ann_vol / max(ann_ret, 0.01)) * 50, 0), 100) if ann_ret > 0 else 0
        div_score = min(n_hold * 8, 100)

        overall = (win_score * 0.15 + sharpe_score * 0.2 + sortino_score * 0.15 + dd_score * 0.15 + pf_score * 0.1 + consistency * 0.15 + div_score * 0.1)

        def _grade(score):
            if score >= 90: return "A+", "#00ff9d"
            elif score >= 80: return "A", "#00ff9d"
            elif score >= 70: return "B+", "#ffd700"
            elif score >= 60: return "B", "#ffd700"
            elif score >= 50: return "C", "#ff9900"
            elif score >= 40: return "D", "#ff3366"
            else: return "F", "#ff3366"

        grade, grade_color = _grade(overall)

        result_col.controls.append(ft.Row([
            _k("Overall Score", f"{overall:.0f}/100", grade_color),
            _k("Grade", grade, grade_color),
            _k("Win Rate", f"{win_rate:.0%}", "#00ff9d" if win_rate > 0.5 else "#ff3366"),
            _k("Max Drawdown", f"{max_dd:.1%}", "#ff3366"),
        ], spacing=4))

        skill_items = [
            ("Win Rate", win_score, "#00ff9d"),
            ("Risk-Adjusted (Sharpe)", sharpe_score, "#00bfff"),
            ("Downside Mgmt (Sortino)", sortino_score, "#9966ff"),
            ("Drawdown Control", dd_score, "#ff9900"),
            ("Profit Factor", pf_score, "#ffd700"),
            ("Consistency", consistency, "#00ff9d"),
            ("Diversification", div_score, "#00bfff"),
        ]
        for label, score, color in skill_items:
            result_col.controls.append(_bar(label, score, color))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 8. DAY-OF-WEEK PERFORMANCE ===================
        result_col.controls.append(_section_title("DAY-OF-WEEK PERFORMANCE", "#00bfff"))
        if dow:
            for day_name, ret in dow.items():
                dc = "#00ff9d" if ret > 0 else "#ff3366"
                bar_w = max(abs(ret) * 300, 3)
                result_col.controls.append(ft.Row([
                    ft.Text(day_name, size=12, color="#ffffff", width=60),
                    ft.Container(width=bar_w, height=12, bgcolor=dc, border_radius=3),
                    ft.Text(f"{ret:.1%}", size=11, color=dc),
                ], spacing=8))
        else:
            result_col.controls.append(ft.Text("No returns data available.", size=12, color="#888888"))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 9. MONTHLY SEASONALITY ===================
        result_col.controls.append(_section_title("MONTHLY SEASONALITY", "#ffd700"))
        if season:
            for mo_name, ret in season.items():
                mc = "#00ff9d" if ret > 0 else "#ff3366"
                bar_w = max(abs(ret) * 200, 3)
                result_col.controls.append(ft.Row([
                    ft.Text(mo_name, size=12, color="#ffffff", width=40),
                    ft.Container(width=bar_w, height=12, bgcolor=mc, border_radius=3),
                    ft.Text(f"{ret:.1%}", size=11, color=mc),
                ], spacing=8))
        else:
            result_col.controls.append(ft.Text("No returns data available.", size=12, color="#888888"))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 10. BEST & WORST PERIODS ===================
        result_col.controls.append(_section_title("BEST & WORST MONTHS", "#ff9900"))
        best = bw.get('best', {})
        worst = bw.get('worst', {})
        if best:
            bp = best.get('period', 'N/A')
            br = best.get('return', 0)
            result_col.controls.append(ft.Row([
                ft.Icon(ft.Icons.TRENDING_UP, color="#00ff9d", size=20),
                ft.Text(f"Best: {bp}", size=13, color="#00ff9d", weight=ft.FontWeight.BOLD),
                ft.Text(f"{br:.1%}", size=13, color="#00ff9d"),
            ], spacing=8))
        if worst:
            wp = worst.get('period', 'N/A')
            wr = worst.get('return', 0)
            result_col.controls.append(ft.Row([
                ft.Icon(ft.Icons.TRENDING_DOWN, color="#ff3366", size=20),
                ft.Text(f"Worst: {wp}", size=13, color="#ff3366", weight=ft.FontWeight.BOLD),
                ft.Text(f"{wr:.1%}", size=13, color="#ff3366"),
            ], spacing=8))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 11. WIN/LOSS STREAKS & RECOVERY ===================
        result_col.controls.append(_section_title("STREAKS & RECOVERY", "#9966ff"))
        max_wins = wl.get('longest_win', 0) if isinstance(wl, dict) else 0
        max_losses = wl.get('longest_loss', 0) if isinstance(wl, dict) else 0
        rec_days = rec.get('avg_recovery_days', 0) if isinstance(rec, dict) else 0
        result_col.controls.append(ft.Row([
            _k("Best Win Streak", f"{max_wins} days", "#00ff9d"),
            _k("Worst Loss Streak", f"{max_losses} days", "#ff3366"),
            _k("Avg Recovery", f"{rec_days:.0f} days", "#ffd700"),
            _k("Sortino Ratio", f"{sortino:.2f}", "#00bfff"),
        ], spacing=4))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 12. ROLLING SHARPE CHART ===================
        result_col.controls.append(_section_title("ROLLING SHARPE RATIO (60-DAY)", "#00bfff"))
        rs_chart = data.chart_rolling_sharpe()
        result_col.controls.append(_chart_image(rs_chart))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 13. ROLLING VOLATILITY CHART ===================
        result_col.controls.append(_section_title("ROLLING VOLATILITY (30-DAY)", "#ff9900"))
        rv_chart = data.chart_rolling_volatility()
        result_col.controls.append(_chart_image(rv_chart))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 14. BENCHMARK COMPARISON ===================
        result_col.controls.append(_section_title("BENCHMARK COMPARISON", "#ffd700"))
        bm_chart = data.chart_benchmark_overlay()
        result_col.controls.append(_chart_image(bm_chart))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 16. MONTE CARLO SIMULATION ===================
        result_col.controls.append(_section_title("MONTE CARLO SIMULATION (5-YEAR PROJECTION)", "#9966ff"))
        mc_chart = data.chart_monte_carlo()
        result_col.controls.append(_chart_image(mc_chart))
        mc_stats = data.monte_carlo_portfolio(n_sims=1000, horizon=252*5)
        if mc_stats and mc_stats.get('median_final', 0):
            mc_init = mc_stats.get('initial', 0)
            mc_med = mc_stats['median_final']
            mc_p5 = mc_stats.get('p5', 0)
            mc_p95 = mc_stats.get('p95', 0)
            mc_best = mc_stats.get('best', 0)
            mc_worst = mc_stats.get('worst', 0)
            result_col.controls.append(ft.Row([
                _k("Initial", f"${mc_init:,.0f}", "#aaaaaa"),
                _k("Median (5yr)", f"${mc_med:,.0f}", "#00ff9d"),
                _k("5th %ile", f"${mc_p5:,.0f}", "#ff3366"),
                _k("95th %ile", f"${mc_p95:,.0f}", "#00ff9d"),
                _k("Best/Worst", f"${mc_best:,.0f} / ${mc_worst:,.0f}", "#ffd700"),
            ], spacing=4))
            mc_var = data.monte_carlo_var()
            mc_cvar = data.monte_carlo_cvar()
            if mc_var:
                result_col.controls.append(ft.Row([
                    _k("MC VaR 95%", f"{mc_var:.2%}", "#ff3366"),
                    _k("MC CVaR 95%", f"{mc_cvar:.2%}", "#ff3366"),
                ], spacing=4))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 17. AI RECOMMENDATIONS & PATTERN DETECTION ===================
        recs = data.get_recommendations()
        patterns = data.detect_patterns()
        if recs and recs.get('recommendations'):
            result_col.controls.append(_section_title("PORTFOLIO RECOMMENDATIONS", "#00ff9d"))
            result_col.controls.append(ft.Text(recs.get('summary', ''), size=13, color="#ffd700", weight=ft.FontWeight.BOLD))
            for r in recs['recommendations']:
                result_col.controls.append(ft.Row([
                    ft.Icon(ft.Icons.LIGHTBULB, color="#ffd700", size=16),
                    ft.Text(r, size=12, color="#cccccc"),
                ], spacing=8))
            result_col.controls.append(ft.Divider(height=1, color="#333333"))
        if patterns and patterns.get('patterns'):
            result_col.controls.append(_section_title("DETECTED PATTERNS", "#00bfff"))
            result_col.controls.append(ft.Text(patterns.get('summary', ''), size=13, color="#00bfff", weight=ft.FontWeight.BOLD))
            for p in patterns['patterns']:
                result_col.controls.append(ft.Row([
                    ft.Icon(ft.Icons.INSIGHTS, color="#00bfff", size=16),
                    ft.Text(p, size=12, color="#cccccc"),
                ], spacing=8))
            result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 18. PORTFOLIO EVOLUTION TIMELINE ===================
        result_col.controls.append(_section_title("PORTFOLIO EVOLUTION", "#9966ff"))
        if not data.master_df.empty and 'date' in data.master_df.columns and 'symbol' in data.master_df.columns:
            df = data.master_df.sort_values('date')
            unique_syms = df['symbol'].unique()
            # First appearance per symbol
            first_seen = df.groupby('symbol')['date'].min().sort_values()
            result_col.controls.append(ft.Text(f"{len(unique_syms)} unique assets traded across your history", size=12, color="#aaaaaa"))
            for sym, dt in first_seen.items():
                dt_str = str(dt.date()) if pd.notna(dt) else 'N/A'
                is_current = sym in [h['symbol'] for h in holdings]
                sc = "#00ff9d" if is_current else "#666666"
                status = "ACTIVE" if is_current else "CLOSED"
                result_col.controls.append(ft.Row([
                    ft.Text(dt_str, size=11, color="#888888", width=90),
                    ft.Icon(ft.Icons.CIRCLE, color=sc, size=10),
                    ft.Text(sym, size=12, color=sc, width=80, weight=ft.FontWeight.BOLD),
                    ft.Text(status, size=10, color=sc),
                ], spacing=6))
        else:
            result_col.controls.append(ft.Text("Import trade data to see evolution timeline.", size=13, color="#888888"))
        result_col.controls.append(ft.Divider(height=1, color="#333333"))

        # =================== 17. INVESTOR PROFILE SUMMARY ===================
        result_col.controls.append(_section_title("INVESTOR PROFILE SUMMARY", "#ffd700"))
        # Determine profile
        if n_hold >= 15 and ann_vol < 0.2:
            profile = "Conservative Diversifier"
            profile_desc = "You spread risk across many assets with low volatility. Steady growth style."
        elif n_hold >= 10 and sharpe > 1.0:
            profile = "Balanced Optimizer"
            profile_desc = "Well-diversified with strong risk-adjusted returns. Efficient portfolio."
        elif n_hold <= 5 and ann_vol > 0.3:
            profile = "Concentrated Risk-Taker"
            profile_desc = "Few high-conviction bets with high volatility. High risk, high reward."
        elif ann_ret > 0.15:
            profile = "Growth Seeker"
            profile_desc = "Focused on high returns. Willing to accept higher risk for growth."
        elif max_dd < -0.3:
            profile = "Resilient Survivor"
            profile_desc = "Weathered significant drawdowns but kept going. Experience builds strength."
        elif win_rate > 0.55:
            profile = "Consistent Winner"
            profile_desc = "More winning days than losing. Your edge compounds over time."
        else:
            profile = "Emerging Investor"
            profile_desc = "Building your track record. Import more data to refine your profile."

        result_col.controls.append(ft.Container(
            content=ft.Column([
                ft.Text(profile, size=22, weight=ft.FontWeight.BOLD, color="#ffd700"),
                ft.Text(profile_desc, size=13, color="#cccccc"),
            ], spacing=4),
            bgcolor="#1a1a2e", padding=15, border_radius=12,
        ))

        return _card(ft.Column([
            ft.Text("INVESTMENT PROGRESSION", size=24, weight=ft.FontWeight.BOLD, color="#00ff9d"),
            ft.Text("Your complete investment growth story — every metric, milestone, and insight from your portfolio data", size=12, color="#aaaaaa"),
            ft.Divider(height=2, color="#333333"),
            result_col,
        ], scroll=ft.ScrollMode.AUTO, spacing=8))

    # ====================== MANUAL ENTRY TAB ======================
    def manual_entry_tab():
        """Form for manually entering holdings/trades without importing files.
        Includes a save button, a table of manually entered records, and
        clear/delete controls."""
        col = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=12)
        col.controls.append(ft.Text("MANUAL DATA ENTRY", size=22, weight=ft.FontWeight.BOLD, color="#00ff9d"))
        col.controls.append(ft.Text(
            "Enter holdings or trades manually — no file needed. All bookkeeping "
            "rules apply: cost basis is derived from the fields you provide, "
            "gain/loss is computed when basis is known, and the math audit runs "
            "automatically on save.", size=12, color="#aaaaaa"))

        # ---- Form fields ----
        f_date = ft.TextField(label="Date *", value=datetime.now().strftime("%Y-%m-%d"),
                              hint_text="YYYY-MM-DD", width=150,
                              border_color="#00ff9d", color="#ffffff", text_size=13, dense=True)
        f_sym = ft.TextField(label="Symbol *", hint_text="AAPL", width=120,
                             border_color="#00ff9d", color="#ffffff", text_size=13, dense=True)
        f_qty = ft.TextField(label="Quantity *", hint_text="100", width=120,
                             border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                             keyboard_type=ft.KeyboardType.NUMBER)
        f_price = ft.TextField(label="Price ($)", hint_text="150.00", width=120,
                               border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                               keyboard_type=ft.KeyboardType.NUMBER)
        f_cb = ft.TextField(label="Cost Basis ($)", hint_text="14000", width=140,
                            border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                            keyboard_type=ft.KeyboardType.NUMBER)
        f_cps = ft.TextField(label="Cost/Share ($)", hint_text="140.00", width=140,
                             border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                             keyboard_type=ft.KeyboardType.NUMBER)
        f_mv = ft.TextField(label="Market Value ($)", hint_text="15000", width=150,
                            border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                            keyboard_type=ft.KeyboardType.NUMBER)
        f_gl = ft.TextField(label="Gain/Loss ($)", hint_text="1000", width=140,
                            border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                            keyboard_type=ft.KeyboardType.NUMBER)
        f_glp = ft.TextField(label="Gain/Loss (%)", hint_text="7.14", width=140,
                              border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                              keyboard_type=ft.KeyboardType.NUMBER)
        f_desc = ft.TextField(label="Description", hint_text="Optional note", width=200,
                              border_color="#00ff9d", color="#ffffff", text_size=13, dense=True)
        f_type = ft.TextField(label="Asset Type", hint_text="Stock", width=120,
                              border_color="#00ff9d", color="#ffffff", text_size=13, dense=True)
        f_acct = ft.TextField(label="Account", hint_text="Brokerage", width=140,
                              border_color="#00ff9d", color="#ffffff", text_size=13, dense=True)
        f_action = ft.Dropdown(label="Action", value="hold", width=140,
                               border_color="#00ff9d", color="#ffffff", text_size=13, dense=True,
                               options=[
                                   ft.dropdown.Option("hold", "Hold"),
                                   ft.dropdown.Option("buy", "Buy"),
                                   ft.dropdown.Option("sell", "Sell"),
                                   ft.dropdown.Option("dividend", "Dividend"),
                                   ft.dropdown.Option("transfer", "Transfer"),
                               ])

        # ---- Save status ----
        save_status = ft.Text("", size=13, color="#00ff9d", italic=True)

        # ---- Manual records table ----
        records_container = ft.Column(spacing=4)

        def _refresh_records():
            records_container.controls.clear()
            manual_recs = []
            if not data.master_df.empty and 'source_file' in data.master_df.columns:
                manual_recs = data.master_df[data.master_df['source_file'] == 'manual'].to_dict('records')
            if not manual_recs:
                records_container.controls.append(ft.Text(
                    "No manual entries yet. Fill the form above and click SAVE.", size=13, color="#888888"))
            else:
                rows = []
                for r in manual_recs:
                    dt = str(r.get('date', ''))[:10]
                    sym = str(r.get('symbol', ''))
                    qty = r.get('quantity', 0)
                    prc = r.get('price', 0)
                    cb = r.get('cost_basis', 0)
                    gl = r.get('gain_loss', 0)
                    gl_c = "#00ff9d" if (gl or 0) >= 0 else "#ff3366"
                    rows.append(ft.DataRow(cells=[
                        ft.DataCell(ft.Text(dt, color="#aaaaaa")),
                        ft.DataCell(ft.Text(sym, color="#ffffff", weight=ft.FontWeight.BOLD)),
                        ft.DataCell(ft.Text(f"{qty:.2f}" if qty else "N/A", color="#ffffff")),
                        ft.DataCell(ft.Text(f"${prc:,.2f}" if prc else "N/A", color="#ffd700")),
                        ft.DataCell(ft.Text(f"${cb:,.0f}" if cb else "N/A", color="#aaaaaa")),
                        ft.DataCell(ft.Text(f"${gl:,.0f}" if gl else "N/A", color=gl_c)),
                    ]))
                records_container.controls.append(ft.DataTable(
                    columns=[
                        ft.DataColumn(ft.Text("Date", color="#00ff9d")),
                        ft.DataColumn(ft.Text("Symbol", color="#00ff9d")),
                        ft.DataColumn(ft.Text("Qty", color="#00ff9d")),
                        ft.DataColumn(ft.Text("Price", color="#00ff9d")),
                        ft.DataColumn(ft.Text("Cost Basis", color="#00ff9d")),
                        ft.DataColumn(ft.Text("G/L", color="#00ff9d")),
                    ],
                    rows=rows, heading_row_color="#1a1a2e",
                ))
                records_container.controls.append(ft.Text(
                    f"{len(manual_recs)} manual record(s)", size=11, color="#666666"))
            page.update()

        def _save(e):
            # Validate required fields
            if not f_date.value or not f_sym.value or not f_qty.value:
                save_status.value = "Error: Date, Symbol, and Quantity are required."
                save_status.color = "#ff3366"
                page.update()
                return
            ok, msg = data.add_manual_record(
                date=f_date.value, symbol=f_sym.value, quantity=f_qty.value,
                price=f_price.value, cost_basis=f_cb.value, cost_per_share=f_cps.value,
                market_value=f_mv.value, gain_loss=f_gl.value, gain_loss_pct=f_glp.value,
                description=f_desc.value, asset_type=f_type.value,
                account=f_acct.value, action=f_action.value, source='manual')
            if ok:
                save_status.value = f"✓ {msg}"
                save_status.color = "#00ff9d"
                # Clear form fields for next entry
                f_sym.value = ""
                f_qty.value = ""
                f_price.value = ""
                f_cb.value = ""
                f_cps.value = ""
                f_mv.value = ""
                f_gl.value = ""
                f_glp.value = ""
                f_desc.value = ""
                f_type.value = ""
                _refresh_records()
                # Run audit and show result
                ap, af, askip = data.audit_summary()
                if af > 0:
                    show_snack(f"Saved — MATH AUDIT: {af} check(s) FAILED! See Math Audit tab.", "#663300")
                else:
                    show_snack(f"Saved — math verified: {ap} checks passed", "#006644")
            else:
                save_status.value = f"Error: {msg}"
                save_status.color = "#ff3366"
            page.update()

        def _delete_manual(e):
            deleted = data.delete_records_by_source('manual')
            if deleted > 0:
                save_status.value = f"Deleted {deleted} manual record(s)."
                save_status.color = "#ff9900"
                _refresh_records()
                show_snack(f"Deleted {deleted} manual record(s)", "#663300")
            else:
                save_status.value = "No manual records to delete."
                save_status.color = "#888888"
            page.update()

        def _clear_all(e):
            data.clear_all_data()
            save_status.value = "All data cleared."
            save_status.color = "#ff3366"
            _refresh_records()
            show_snack("All data cleared.", "#663300")
            page.update()

        # ---- Layout ----
        col.controls.append(ft.Container(
            content=ft.Column([
                ft.Text("ENTER HOLDING / TRADE", size=15, weight=ft.FontWeight.BOLD, color="#ffd700"),
                ft.Row([f_date, f_sym, f_qty, f_price, f_action], spacing=6, wrap=True),
                ft.Row([f_cb, f_cps, f_mv, f_gl, f_glp], spacing=6, wrap=True),
                ft.Row([f_desc, f_type, f_acct], spacing=6, wrap=True),
                ft.Row([
                    ft.Button("SAVE", bgcolor="#00ff9d", color="#0a0a0a",
                              style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                              on_click=_save),
                    ft.Button("DELETE MANUAL", bgcolor="#1a1a2e", color="#ff3366",
                              style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                              on_click=_delete_manual),
                    ft.Button("CLEAR ALL DATA", bgcolor="#1a1a2e", color="#ff9900",
                              style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
                              on_click=_clear_all),
                ], spacing=8),
                save_status,
            ], spacing=8),
            bgcolor="#121212", padding=15, border_radius=12,
            border=ft.Border.all(1, "#333333"),
        ))

        col.controls.append(ft.Divider(height=1, color="#333333"))
        col.controls.append(ft.Text("MANUAL RECORDS", size=15, weight=ft.FontWeight.BOLD, color="#00bfff"))
        col.controls.append(ft.Container(content=records_container, bgcolor="#0f0f0f", padding=10, border_radius=10))

        _refresh_records()
        return _card(col)

    # ====================== SAFE BUILD HELPER ======================
    def _safe_build(builder):
        try:
            return builder()
        except Exception as ex:
            return _card(ft.Text(f"Error: {ex}", color="#ff3366", size=16))

    # ====================== CATEGORY DEFINITIONS ======================
    NAV_CATEGORIES = [
        {"icon": ft.Icons.DASHBOARD, "label": "Dashboard",
         "builders": lambda: [dashboard_tab, math_audit_tab, summary_stats_tab, health_score_tab, profit_charts_tab]},
        {"icon": ft.Icons.SHOW_CHART, "label": "Progress",
         "builders": lambda: [progression_tab]},
        {"icon": ft.Icons.FOLDER_OPEN, "label": "Portfolio",
         "builders": lambda: [manual_entry_tab, portfolio_tab, holdings_bar_tab, top_movers_tab, trade_log_tab]},
        {"icon": ft.Icons.ANALYTICS, "label": "Analysis",
         "builders": lambda: [analysis_tab, market_graphs_tab, sector_tab, attribution_tab, returns_dist_tab, monthly_heatmap_tab, benchmark_tab, correlation_dive_tab, risk_returns_tab]},
        {"icon": ft.Icons.SHIELD, "label": "Risk",
         "builders": lambda: [risk_radar_tab, diversification_tab, market_regime_tab, drawdown_tab, rolling_sharpe_tab, rolling_vol_tab, streaks_tab]},
        {"icon": ft.Icons.INFO_OUTLINE, "label": "About",
         "builders": None},
    ]

    # ====================== CONTENT AREA ======================
    content_area = ft.Column(scroll=ft.ScrollMode.AUTO, expand=True, spacing=15)

    def _import_bar():
        return ft.Container(
            content=ft.Column([
                ft.Row([
                    folder_field,
                    ft.Button("SCAN", bgcolor="#1a1a2e", color="#00bfff",
                              style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
                              on_click=scan_folder, tooltip="Scan folder for importable files"),
                    ft.Button("IMPORT SELECTED", bgcolor="#00ff9d", color="#0a0a0a",
                              style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
                              on_click=do_import),
                    ft.Button("REFRESH", bgcolor="#1a1a2e", color="#00ff9d",
                              style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
                              on_click=lambda e: refresh_current(e)),
                ], spacing=8),
                import_status,
                ft.Container(
                    content=file_list_col,
                    bgcolor="#0f0f0f",
                    border=ft.Border.all(1, "#333333"),
                    border_radius=10,
                    padding=8,
                    height=180,
                ),
            ], spacing=6),
            padding=ft.Padding(left=0, top=0, right=0, bottom=10),
        )

    def _loading_placeholder(label="Loading..."):
        return ft.Container(
            content=ft.Column([
                ft.ProgressRing(width=40, height=40, stroke_width=3, color="#00ff9d"),
                ft.Text(label, size=16, color="#888888", italic=True),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=12),
            padding=60, expand=True,
        )

    # load_state guards against overlapping background builds (rapid nav clicks)
    _load_token = {"seq": 0}

    def load_category(index):
        # Increment token so a stale background build can detect it's been
        # superseded and abort (prevents an older build overwriting a newer one).
        _load_token["seq"] += 1
        my_token = _load_token["seq"]
        content_area.controls.clear()
        cat = NAV_CATEGORIES[index]
        # Show loading placeholder immediately
        content_area.controls.append(_loading_placeholder(f"Loading {cat['label']}..."))
        page.update()

        def _build_in_background():
            # Build all controls off the UI thread so the placeholder above
            # actually renders and the page stays responsive. Building on the
            # UI thread blocked the render until every chart was generated.
            try:
                if cat["label"] == "About":
                    built = [build_about_page()]
                elif cat["label"] == "Dashboard":
                    built = [_import_bar()]
                    built.extend(_safe_build(b) for b in cat["builders"]())
                else:
                    builders = cat["builders"]()
                    grid = ft.ResponsiveRow(spacing=12, run_spacing=12)
                    cols = {"xs": 12, "sm": 12, "md": 6, "lg": 6, "xl": 6} if len(builders) > 1 else {"xs": 12}
                    for b in builders:
                        grid.controls.append(ft.Container(content=_safe_build(b), col=cols))
                    built = [grid]
                err = None
            except Exception as ex:
                built = []
                err = ex
            # Apply only if this build is still the latest request
            def _apply():
                if my_token != _load_token["seq"]:
                    return  # superseded by a newer nav click — discard
                content_area.controls.clear()
                if err is not None:
                    content_area.controls.append(ft.Text(f"Error loading tab: {err}", color="#ff3366", size=14))
                else:
                    content_area.controls.extend(built)
                page.update()
            try:
                _apply()
            except Exception:
                pass

        threading.Thread(target=_build_in_background, daemon=True).start()

    def refresh_current(e):
        threading.Thread(target=update_live_ticker, daemon=True).start()
        load_category(nav_rail.selected_index)
        show_snack("Refreshed!", "#006644")

    # ====================== NAVIGATION RAIL ======================
    nav_rail = ft.NavigationRail(
        selected_index=0,
        label_type=ft.NavigationRailLabelType.ALL,
        min_width=80,
        min_extended_width=180,
        bgcolor="#121212",
        indicator_color="#00ff9d",
        destinations=[
            ft.NavigationRailDestination(icon=c["icon"], label=c["label"])
            for c in NAV_CATEGORIES
        ],
        on_change=lambda e: load_category(e.control.selected_index),
    )

    # ====================== LAYOUT ======================
    load_category(0)

    # Stop server when browser tab is closed
    def on_disconnect(e):
        try:
            data.close()
        except Exception:
            pass
        os._exit(0)
    page.on_disconnect = on_disconnect

    page.add(
        snack,
        header,
        ft.Stack(
            [
                ft.Row(
                    [
                        nav_rail,
                        ft.VerticalDivider(width=1, color="#333333"),
                        ft.Container(
                            content=content_area,
                            expand=True,
                            padding=15,
                            bgcolor="#0f0f0f",
                            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
                        ),
                    ],
                    expand=True,
                ),
                main_loading_overlay,
            ],
            expand=True,
        ),
    )
    page.update()

    threading.Thread(target=update_live_ticker, daemon=True).start()


if __name__ == "__main__":
    ft.run(main, view=ft.AppView.WEB_BROWSER, port=8550)