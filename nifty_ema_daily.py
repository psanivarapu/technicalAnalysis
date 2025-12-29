import yfinance as yf
import pandas as pd
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from datetime import datetime, timedelta

# ============= CONFIGURATION =============
SPREADSHEET_ID = ""  # Get from Google Sheet URL
CREDENTIALS_FILE = "credentials.json"  # Your Google API JSON file
SHEET_NAME = "NIFTY_EMAs"  # Name of the sheet tab

# ============= GOOGLE SHEETS SETUP =============
def authenticate_google_sheets():
    """Authenticate and return gspread client."""
    scope = ['https://spreadsheets.google.com/feeds', 
             'https://www.googleapis.com/auth/drive']
    credentials = ServiceAccountCredentials.from_json_keyfile_name(
        CREDENTIALS_FILE, scope)
    gc = gspread.authorize(credentials)
    return gc

# ============= FETCH LAST N DAYS OF DATA =============
def fetch_nifty_data(days_back=250):
    """
    Fetch NIFTY 50 historical data for the last N days (to calculate indicators).
    days_back: number of days of historical data to fetch for calculation.
    """
    end_date = datetime.today()
    start_date = end_date - timedelta(days=days_back)
    
    print(f"Fetching NIFTY data from {start_date.date()} to {end_date.date()}...")
    
    # Download NIFTY 50 data using yfinance
    df = yf.download("^NSEI", start=start_date, end=end_date, 
                     interval='1d', progress=False, auto_adjust=False)
    
    if df.empty:
        print("Error: No data fetched. Check ticker and date range.")
        return None
    
    print(f"Columns in downloaded data: {list(df.columns)}")
    
    # Reset index to make Date a column
    df = df.reset_index()
    
    # Handle column names (yfinance might use different names)
    close_col = None
    for col in ['Close', 'close', 'Adj Close', 'adj close']:
        if col in df.columns:
            close_col = col
            break
    
    if close_col is None:
        print(f"❌ Error: Could not find Close price column. Available columns: {list(df.columns)}")
        return None
    
    # Select Date, High, Low, and Close columns
    df = df[['Date', 'High', 'Low', close_col]].copy()
    df.columns = ['Date', 'High', 'Low', 'Close']
    
    # Remove rows with NaN values
    df = df.dropna(subset=['Close', 'High', 'Low'])
    
    if df.empty:
        print("Error: All price data are NaN.")
        return None
    
    # Convert Date to string format
    df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
    
    # Ensure prices are numeric
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df['High'] = pd.to_numeric(df['High'], errors='coerce')
    df['Low'] = pd.to_numeric(df['Low'], errors='coerce')
    
    # Remove any NaN that might have been created during conversion
    df = df.dropna(subset=['Close', 'High', 'Low'])
    
    print(f"✅ Fetched {len(df)} days of NIFTY data")
    print(f"   First date: {df['Date'].iloc[0]}")
    print(f"   Last date: {df['Date'].iloc[-1]}")
    print(f"   Last close: {df['Close'].iloc[-1]}")
    
    return df

# ============= FETCH INDIA VIX DATA =============
def fetch_india_vix():
    """
    Fetch the latest India VIX value (ticker: ^INDIAVIX)
    """
    try:
        print("Fetching India VIX data...")
        vix_data = yf.download("^INDIAVIX", period="1d", progress=False)
        
        if vix_data.empty:
            print("⚠️  Warning: Could not fetch India VIX data")
            return None
        
        # Get the latest close value
        latest_vix = vix_data['Close'].iloc[-1]
        print(f"✅ India VIX: {latest_vix}")
        
        return round(float(latest_vix), 2)
    
    except Exception as e:
        print(f"⚠️  Warning: Error fetching India VIX: {e}")
        return None

# ============= CALCULATE EMAs =============
def calculate_ema(prices, period):
    """
    Calculate Exponential Moving Average using pandas ewm method.
    Formula: EMA = Price(t) × k + EMA(y) × (1 − k)
    where k = 2 / (period + 1)
    """
    return prices.ewm(span=period, adjust=False).mean()

# ============= CALCULATE RSI =============
def calculate_rsi(prices, period=14):
    """
    Calculate Relative Strength Index (RSI).
    
    Formula:
    RSI = 100 - (100 / (1 + RS))
    where RS = Average Gain / Average Loss
    """
    # Calculate price changes
    delta = prices.diff()
    
    # Separate gains and losses
    gains = delta.where(delta > 0, 0)
    losses = -delta.where(delta < 0, 0)
    
    # Calculate average gains and losses
    avg_gains = gains.ewm(span=period, adjust=False).mean()
    avg_losses = losses.ewm(span=period, adjust=False).mean()
    
    # Calculate RS and RSI
    rs = avg_gains / avg_losses
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

# ============= CALCULATE MACD =============
def calculate_macd(prices):
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Returns:
    - MACD line: 12-EMA minus 26-EMA
    - Signal line: 9-EMA of MACD line
    - Histogram: MACD line minus Signal line
    """
    # Calculate 12-EMA and 26-EMA
    ema_12 = calculate_ema(prices, 12)
    ema_26 = calculate_ema(prices, 26)
    
    # MACD line
    macd_line = ema_12 - ema_26
    
    # Signal line (9-EMA of MACD line)
    signal_line = calculate_ema(macd_line, 9)
    
    # Histogram (MACD line - Signal line)
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram

# ============= CALCULATE SUPPORT AND RESISTANCE =============
def calculate_support_resistance(df, lookback=20):
    """
    Calculate Support and Resistance levels based on recent price action.
    
    Support: Average of the last N lows
    Resistance: Average of the last N highs
    
    lookback: number of days to look back for calculating support/resistance
    """
    # Get the last lookback days
    recent_data = df.tail(lookback)
    
    # Support = average of recent lows
    support = recent_data['Low'].mean()
    
    # Resistance = average of recent highs
    resistance = recent_data['High'].mean()
    
    return support, resistance

# ============= CALCULATE ALL INDICATORS =============
def calculate_all_indicators(df, lookback=20):
    """
    Calculate all indicators for today (last row):
    - 20-EMA, 50-EMA, 200-EMA
    - Support and Resistance
    - RSI 14
    - MACD line, Signal line, Histogram
    - India VIX
    
    Returns a dict with today's date and all indicator values.
    """
    try:
        # Calculate EMAs for all rows
        df['EMA_20'] = calculate_ema(df['Close'], 20)
        df['EMA_50'] = calculate_ema(df['Close'], 50)
        df['EMA_200'] = calculate_ema(df['Close'], 200)
        
        # Calculate RSI 14
        df['RSI_14'] = calculate_rsi(df['Close'], period=14)
        
        # Calculate MACD
        macd_line, signal_line, histogram = calculate_macd(df['Close'])
        df['MACD'] = macd_line
        df['Signal_Line'] = signal_line
        df['Histogram'] = histogram
        
        # Get today's values (last row)
        today_row = df.iloc[-1]
        
        # Calculate Support and Resistance
        support, resistance = calculate_support_resistance(df, lookback=lookback)
        
        # Fetch India VIX
        india_vix = fetch_india_vix()
        
        # Validate that values are numeric
        close_val = today_row['Close']
        ema_20_val = today_row['EMA_20']
        ema_50_val = today_row['EMA_50']
        ema_200_val = today_row['EMA_200']
        rsi_val = today_row['RSI_14']
        macd_val = today_row['MACD']
        signal_val = today_row['Signal_Line']
        histogram_val = today_row['Histogram']
        
        # Check for NaN values
        if pd.isna(close_val) or pd.isna(ema_20_val) or pd.isna(ema_50_val) or pd.isna(ema_200_val):
            print("⚠️  Warning: Some indicator values are NaN.")
        
        result = {
            'Date': str(today_row['Date']),
            'Close': round(float(close_val), 2) if not pd.isna(close_val) else 0,
            'EMA_20': round(float(ema_20_val), 2) if not pd.isna(ema_20_val) else 0,
            'EMA_50': round(float(ema_50_val), 2) if not pd.isna(ema_50_val) else 0,
            'EMA_200': round(float(ema_200_val), 2) if not pd.isna(ema_200_val) else 0,
            'Support': round(float(support), 2) if not pd.isna(support) else 0,
            'Resistance': round(float(resistance), 2) if not pd.isna(resistance) else 0,
            'RSI_14': round(float(rsi_val), 2) if not pd.isna(rsi_val) else 0,
            'MACD': round(float(macd_val), 4) if not pd.isna(macd_val) else 0,
            'Signal_Line': round(float(signal_val), 4) if not pd.isna(signal_val) else 0,
            'Histogram': round(float(histogram_val), 4) if not pd.isna(histogram_val) else 0,
            'India_VIX': india_vix if india_vix is not None else 0,
        }
        
        print(f"✅ Calculated all indicators successfully")
        
        return result
    
    except Exception as e:
        print(f"❌ Error calculating indicators: {e}")
        print(f"   Last row data:\n{df.iloc[-1]}")
        raise

# ============= APPEND ROW TO GOOGLE SHEET =============
def append_row_to_google_sheet(data, spreadsheet_id, sheet_name, 
                               credentials_file):
    """
    Append a single row to Google Sheet with all calculated indicators.
    Uses append_row to add to the end without overwriting.
    """
    try:
        gc = authenticate_google_sheets()
        spreadsheet = gc.open_by_key(spreadsheet_id)
        
        # Try to get existing sheet, or create if it doesn't exist
        try:
            worksheet = spreadsheet.worksheet(sheet_name)
        except gspread.exceptions.WorksheetNotFound:
            print(f"Sheet '{sheet_name}' not found. Creating new sheet...")
            worksheet = spreadsheet.add_worksheet(title=sheet_name, 
                                                  rows=1000, cols=13)
            # Add header row with all columns
            headers = ['Date', 'Close', 'EMA_20', 'EMA_50', 'EMA_200', 'Support', 
                      'Resistance', 'RSI_14', 'MACD', 'Signal_Line', 'Histogram', 'India_VIX']
            worksheet.append_row(headers)
            print("✅ Created new sheet with headers")
        
        # Prepare data row in correct order
        row_data = [
            data['Date'],
            data['Close'],
            data['EMA_20'],
            data['EMA_50'],
            data['EMA_200'],
            data['Support'],
            data['Resistance'],
            data['RSI_14'],
            data['MACD'],
            data['Signal_Line'],
            data['Histogram'],
            data['India_VIX']
        ]
        
        # Append row to the end of the sheet
        worksheet.append_row(row_data)
        
        print(f"✅ Successfully appended row to Google Sheet '{sheet_name}'")
        print(f"   Date: {data['Date']}")
        print(f"   Close: {data['Close']}")
        print(f"   EMA_20: {data['EMA_20']} | EMA_50: {data['EMA_50']} | EMA_200: {data['EMA_200']}")
        print(f"   Support: {data['Support']} | Resistance: {data['Resistance']}")
        print(f"   RSI_14: {data['RSI_14']}")
        print(f"   MACD: {data['MACD']} | Signal: {data['Signal_Line']} | Histogram: {data['Histogram']}")
        print(f"   India VIX: {data['India_VIX']}")
        
    except Exception as e:
        print(f"❌ Error appending to Google Sheet: {e}")
        raise

# ============= MAIN FUNCTION =============
def main():
    """
    Main function: Fetch NIFTY data, calculate all indicators, and append to Google Sheet.
    """
    print("=" * 70)
    print("NIFTY Daily Technical Analysis Calculator")
    print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 1. Fetch NIFTY historical data (last 250 days for calculation)
    df = fetch_nifty_data(days_back=250)
    
    if df is None or df.empty:
        print("❌ Failed to fetch data. Exiting.")
        return
    
    # 2. Calculate all technical indicators
    today_data = calculate_all_indicators(df, lookback=20)
    print(f"✅ Calculated all indicators for today: {today_data['Date']}")
    
    # 3. Append row to Google Sheet
    append_row_to_google_sheet(today_data, SPREADSHEET_ID, SHEET_NAME, 
                               CREDENTIALS_FILE)
    
    print("=" * 70)
    print("Done!")

if __name__ == "__main__":
    main()
