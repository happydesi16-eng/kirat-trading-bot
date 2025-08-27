# kirat-trading-bot
#!/usr/bin/env python3
import os, time, logging, warnings, random, glob, datetime, json
from typing import Dict, Any
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless for Replit
import matplotlib.pyplot as plt
import yfinance as yf
import ta

# -------------------- setup --------------------
warnings.filterwarnings('ignore')
plt.style.use('dark_background')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('chart_generator.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Base chart folder
BASE_CHART_DIR = "charts"

class ProfessionalChartGenerator:
    def __init__(self):
        self.fig_size = (20, 16)
        self.dpi = 300
        self.color_scheme = {
            'background': '#0E1117','grid': '#2D3748','price': '#00D4AA',
            'bullish': '#26A69A','bearish': '#EF5350',
            'ma20': '#FF9800','ma50': '#F44336','ma200': '#9C27B0',
            'support': '#4CAF50','resistance': '#F44336',
            'entry': '#FFEB3B','stop_loss': '#FF5722','take_profit': '#4CAF50'
        }

        # set daily folder
        today = datetime.date.today().strftime("%Y-%m-%d")
        self.chart_dir = os.path.join(BASE_CHART_DIR, today)
        os.makedirs(self.chart_dir, exist_ok=True)
        self.json_log = os.path.join(self.chart_dir, "summary.json")

    def create_complete_trading_chart(self, symbol: str, signal_data: Dict[str, Any] = None) -> str:
        try:
            logger.info(f"Creating chart for {symbol}")
            chart_data = self._fetch_market_data(symbol)
            if not chart_data:
                return self._create_error_chart(symbol, "No market data available")
            if not signal_data:
                df = chart_data.get("1h", next(iter(chart_data.values())))
                signal_data = self._generate_sample_signal(symbol, df)
            out = self._create_chart(symbol, chart_data, signal_data)
            self._log_summary(symbol, signal_data, out)
            self._cleanup_old_charts(symbol)  # clean old ones
            logger.info(f"Chart created: {out}")
            return out
        except Exception as e:
            logger.exception("Chart creation failed")
            return self._create_error_chart(symbol, str(e))

    def _fetch_market_data(self, symbol: str):
        # Forex & Crypto only
        mapping = {
            'XAUUSD':'GC=F','BTCUSD':'BTC-USD','ETHUSD':'ETH-USD',
            'EURUSD':'EURUSD=X','GBPUSD':'GBPUSD=X','USDJPY':'USDJPY=X'
        }
        yf_symbol = mapping.get(symbol, symbol)
        configs = {
            '1d': {'period':'90d','interval':'1d'},
            '4h': {'period':'30d','interval':'1h'},
            '1h': {'period':'7d','interval':'1h'},
            '15m':{'period':'5d','interval':'15m'}
        }
        data = {}
        for tf,cfg in configs.items():
            df = yf.download(yf_symbol, period=cfg['period'], interval=cfg['interval'], progress=False)
            if not df.empty:
                data[tf] = self._add_indicators(df)
        return data

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df)<20: return df
        df['EMA20'] = ta.trend.EMAIndicator(df['Close'], window=20).ema_indicator()
        df['EMA50'] = ta.trend.EMAIndicator(df['Close'], window=50).ema_indicator()
        df['EMA200']= ta.trend.EMAIndicator(df['Close'], window=200).ema_indicator()
        df['RSI']   = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
        return df

    def _create_chart(self, symbol: str, charts: Dict[str,pd.DataFrame], sig: Dict[str,Any]) -> str:
        fig,ax = plt.subplots(figsize=(14,8), facecolor=self.color_scheme['background'])
        df = charts.get("1h", next(iter(charts.values())))
        ax.plot(df.index, df['Close'], color=self.color_scheme['price'], lw=2,label="Price")
        if 'EMA20' in df: ax.plot(df.index, df['EMA20'], color=self.color_scheme['ma20'],label="EMA20")
        if 'EMA50' in df: ax.plot(df.index, df['EMA50'], color=self.color_scheme['ma50'],label="EMA50")
        if 'EMA200'in df: ax.plot(df.index, df['EMA200'],color=self.color_scheme['ma200'],label="EMA200")
        ax.axhline(sig['entry_price'], color=self.color_scheme['entry'], lw=2,label="Entry")
        ax.axhline(sig['stop_loss'],  color=self.color_scheme['stop_loss'], ls="--",label="SL")
        ax.axhline(sig['tp1'], color=self.color_scheme['take_profit'], ls=":",label="TP1")
        ax.legend(); ax.grid(True, alpha=0.2); ax.set_facecolor(self.color_scheme['background'])
        fig.suptitle(f"{symbol} | {sig['direction']} | RR {sig['risk_reward']}", color="white")
        out = os.path.join(self.chart_dir, f"chart_{symbol}_{int(time.time())}.png")
        plt.savefig(out,facecolor=self.color_scheme['background'],dpi=self.dpi); plt.close()
        return out

    def _generate_sample_signal(self,sym:str,df:pd.DataFrame)->Dict[str,Any]:
        cp = df['Close'].iloc[-1] if not df.empty else 100
        entry = cp; stop=cp*0.99; tp1=cp*1.02
        rr = round(abs(tp1-entry)/abs(entry-stop),1)
        return {"symbol":sym,"direction":"BUY","entry_price":round(entry,2),
                "stop_loss":round(stop,2),"tp1":round(tp1,2),"risk_reward":rr}

    def _create_error_chart(self,sym,msg)->str:
        fig,ax=plt.subplots(figsize=(8,6),facecolor="black")
        ax.text(0.5,0.5,f"ERROR: {msg}",ha="center",va="center",color="red",fontsize=14)
        ax.axis("off"); out=os.path.join(self.chart_dir, f"error_{sym}_{int(time.time())}.png")
        plt.savefig(out); plt.close()
        self._log_summary(sym, {"direction":"ERROR","note":msg}, out)
        return out

    def _cleanup_old_charts(self, symbol: str, keep_last: int = 10):
        """Keep only the latest `keep_last` charts per symbol per day."""
        files = sorted(glob.glob(os.path.join(self.chart_dir, f"chart_{symbol}_*.png")), key=os.path.getmtime)
        if len(files) > keep_last:
            for f in files[:-keep_last]:
                try: os.remove(f)
                except: pass

    def _log_summary(self, symbol: str, sig: Dict[str,Any], chart_path: str):
        """Append trade/chart details to daily summary JSON."""
        entry = {
            "timestamp": int(time.time()),
            "symbol": symbol,
            "direction": sig.get("direction","N/A"),
            "entry_price": sig.get("entry_price"),
            "stop_loss": sig.get("stop_loss"),
            "tp1": sig.get("tp1"),
            "risk_reward": sig.get("risk_reward"),
            "chart_file": os.path.basename(chart_path)
        }
        data = []
        if os.path.exists(self.json_log):
            try:
                with open(self.json_log,"r") as f:
                    data = json.load(f)
            except: 
                data = []
        data.append(entry)
        with open(self.json_log,"w") as f:
            json.dump(data,f,indent=2)

# -------------------- run --------------------
def main():
    symbols_env = os.environ.get("SYMBOLS")  # e.g. "BTCUSD,ETHUSD,XAUUSD"
    if symbols_env:
        symbols = [s.strip() for s in symbols_env.split(",")]
    else:
        symbols = [os.environ.get("SYMBOL","XAUUSD")]

    gen = ProfessionalChartGenerator()
    for sym in symbols:
        out = gen.create_complete_trading_chart(sym)
        print(f"Saved: {out}")

if __name__=="__main__":
    main()
