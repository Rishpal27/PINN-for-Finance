import numpy as np
import torch
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.stats import norm
from model import coefficients  
 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # FIX 1: was torch.devive
 

T = 1.0
R = 0.05
 

S0    = None
K     = None
SIGMA = None
S_MAX = None
 

N_INTERIOR = 15000
N_TERMINAL = 1500
N_BOUNDARY = 500
 

LAYERS    = [2, 64, 64, 64, 1]  
EPOCHS    = 5000
LR        = 0.001
LR_STEP   = 1000
LR_GAMMA  = 0.5
LAMBDA_IC = 10
LAMBDA_BC = 10
LOG_EVERY = 100 
 
 

def fetch_market_params(ticker="TSLA", period="1y"):
  
    global S0, K, SIGMA, S_MAX
 
    print(f"Fetching {ticker} data ({period} lookback)")
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
 
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")
 
    prices      = df["Close"].dropna()
    S0          = float(prices.iloc[-1])
    log_returns = np.log(prices / prices.shift(1)).dropna()
    SIGMA       = float(log_returns.std()) * np.sqrt(252)
    K           = S0
    S_MAX       = 3.0 * S0
 
    print(f"  Ticker  : {ticker}")
    print(f"  Spot S0 : ${S0:.2f}")
    print(f"  Strike K: ${K:.2f}  (ATM)")
    print(f"  σ (hist): {SIGMA:.4f}  ({SIGMA*100:.1f}% annualised)")
    print(f"  r       : {R*100:.1f}%")
    print(f"  Domain  : S ∈ [0, {S_MAX:.2f}]\n")
 
    return {"S0": S0, "K": K, "SIGMA": SIGMA, "S_MAX": S_MAX, "prices": prices}
 

def call(S, t):
    tau   = T - t
    price = np.zeros_like(S, dtype=float)
    alive = tau > 0
 
    if np.any(alive):
        Sa = S[alive]
        ta = tau[alive] if hasattr(tau, "__len__") else tau
        d1 = (np.log(Sa / K) + (R + 0.5 * SIGMA**2) * ta) / (SIGMA * np.sqrt(ta))  # FIX 4
        d2 = d1 - SIGMA * np.sqrt(ta)
        price[alive] = Sa * norm.cdf(d1) - K * np.exp(-R * ta) * norm.cdf(d2)
 
    price[~alive] = np.maximum(S[~alive] - K, 0.0)
    return price   
 
 
def bs_delta(S, t):
    tau = T - t   
    if tau <= 0:
        return (S > K).astype(float)
    d1 = (np.log(S / K) + (R + 0.5 * SIGMA**2) * tau) / (SIGMA * np.sqrt(tau))
    return norm.cdf(d1)
 
 
def bs_gamma(S, t):
    tau = T - t
    if tau <= 0:
        return np.zeros_like(S)
    d1 = (np.log(S / K) + (R + 0.5 * SIGMA**2) * tau) / (SIGMA * np.sqrt(tau))
    return norm.pdf(d1) / (S * SIGMA * np.sqrt(tau))
 
 
def bs_theta(S, t):
    tau = T - t
    if tau <= 0:
        return np.zeros_like(S)
    d1 = (np.log(S / K) + (R + 0.5 * SIGMA**2) * tau) / (SIGMA * np.sqrt(tau))
    d2 = d1 - SIGMA * np.sqrt(tau)
    return (- S * norm.pdf(d1) * SIGMA / (2 * np.sqrt(tau))
            - R * K * np.exp(-R * tau) * norm.cdf(d2))
 
 
 
def _to_tensor(x, requires_grad=False):
    return torch.tensor(x, dtype=torch.float32,
                        requires_grad=requires_grad).to(DEVICE)
 
 
def training_points():
    S_int = np.random.uniform(0.01, S_MAX, (N_INTERIOR, 1))
    t_int = np.random.uniform(0.0,  T,     (N_INTERIOR, 1))
    S_ter = np.random.uniform(0.0, S_MAX, (N_TERMINAL, 1))
    t_ter = np.full((N_TERMINAL, 1), T)
    V_ter = np.maximum(S_ter - K, 0.0)
 
    S_bc  = np.zeros((N_BOUNDARY, 1))
    t_bc  = np.random.uniform(0.0, T, (N_BOUNDARY, 1))
    V_bc  = np.zeros((N_BOUNDARY, 1))
 
    return {
        "S_int": _to_tensor(S_int, requires_grad=True),
        "t_int": _to_tensor(t_int, requires_grad=True),
        "S_ter": _to_tensor(S_ter),
        "t_ter": _to_tensor(t_ter),
        "V_ter": _to_tensor(V_ter),
        "S_bc":  _to_tensor(S_bc),
        "t_bc":  _to_tensor(t_bc),
        "V_bc":  _to_tensor(V_bc),
    }
 
def predict(model, S_np, t_np):
    model.eval()
    S_t = torch.tensor(S_np.reshape(-1, 1), dtype=torch.float32).to(DEVICE)
    t_t = torch.tensor(t_np.reshape(-1, 1),  dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        return model(S_t, t_t).cpu().numpy().flatten()

 
def plot_historical_prices(prices, ticker="TSLA"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f"{ticker} — Historical Data Used for σ Calibration",
                 fontsize=14, fontweight="bold")
 
    axes[0].plot(prices.index, prices.values, color="steelblue", lw=1.5)
    axes[0].axhline(S0, color="red", ls="--", lw=1, label=f"Spot S0 = ${S0:.2f}")
    axes[0].set_title("Closing Price")
    axes[0].set_xlabel("Date"); axes[0].set_ylabel("Price ($)")
    axes[0].legend(); axes[0].grid(alpha=0.3)
 
    log_ret = np.log(prices / prices.shift(1)).dropna()
    axes[1].hist(log_ret, bins=60, color="steelblue", edgecolor="white", alpha=0.8)
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_title(f"Daily Log-Returns  (σ_annual = {SIGMA*100:.1f}%)")
    axes[1].set_xlabel("Log-return"); axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3)
 
    plt.tight_layout()
    plt.savefig("tsla_historical.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → tsla_historical.png")
 
 
def plot_option_prices(model, t_snapshots=(0.0, 0.25, 0.5, 0.75), ticker="TSLA"):
    S_vals = np.linspace(0.01, S_MAX, 300)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"PINN vs Analytical Black-Scholes — {ticker} ATM Call  "
                 f"(S0=${S0:.2f}, K=${K:.2f}, σ={SIGMA*100:.1f}%)",
                 fontsize=14, fontweight="bold")
 
    for ax, t_val in zip(axes.flatten(), t_snapshots):
        t_arr  = np.full_like(S_vals, t_val)
        V_bs   = call(S_vals, t_arr)
        V_pinn = predict(model, S_vals, t_arr)
 
        ax.plot(S_vals, V_bs,   "b-",  lw=2, label="Analytical BS")
        ax.plot(S_vals, V_pinn, "r--", lw=2, label="PINN")
        ax.axvline(K,  color="gray",   ls=":", alpha=0.8, label=f"Strike K=${K:.0f}")
        ax.axvline(S0, color="orange", ls=":", alpha=0.8, label=f"Spot S0=${S0:.0f}")
        ax.text(0.05, 0.95,
                f"Max |err| = ${np.max(np.abs(V_pinn - V_bs)):.4f}",
                transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax.set_title(f"t={t_val:.2f}  (τ={T-t_val:.2f} yr)")
        ax.set_xlabel("S"); ax.set_ylabel("V(S,t)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
 
    plt.tight_layout()
    plt.savefig("pinn_vs_bs.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → pinn_vs_bs.png")
 
 
def plot_loss_curves(history):
    epochs = np.arange(1, len(history["total"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(epochs, history["total"], "k-",  lw=2,   label="Total")
    ax.semilogy(epochs, history["pde"],   "b-",  lw=1.5, label="PDE residual")
    ax.semilogy(epochs, history["ic"],    "g-",  lw=1.5, label="Terminal cond")
    ax.semilogy(epochs, history["bc"],    "r-",  lw=1.5, label="Boundary cond")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log)"); ax.set_title("Training Loss")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("pinn_loss.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → pinn_loss.png")
 
 
def plot_greeks(model, t_eval=0.5, ticker="TSLA"):
    S_g = np.linspace(0.01, S_MAX, 300)
    dp, gp, tp = coefficients(model, S_g, t_eval)   
 
    specs = [
        (dp, bs_delta(S_g, t_eval), "Delta",  "Delta"),
        (gp, bs_gamma(S_g, t_eval), "Gamma", "Gamma"),
        (tp, bs_theta(S_g, t_eval), "Theta",  "Theta"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Greeks at t={t_eval} — {ticker}  (σ={SIGMA*100:.1f}%)",
                 fontsize=13, fontweight="bold")
 
    for ax, (pg, bg, title, ylabel) in zip(axes, specs):
        ax.plot(S_g, bg, "b-",  lw=2, label="Analytical")
        ax.plot(S_g, pg, "r--", lw=2, label="PINN")
        ax.axvline(K,  color="gray",   ls=":", alpha=0.7, label="Strike K")
        ax.axvline(S0, color="orange", ls=":", alpha=0.7, label="Spot S0")
        ax.set_title(title); ax.set_xlabel("S ($)"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
 
    plt.tight_layout()
    plt.savefig("pinn_greeks.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved pinn_greeks.png")
 
 
def print_error_summary(model, t_eval=0.5):
    S = np.linspace(0.01, S_MAX, 500)
    V_true = call(S, np.full_like(S, t_eval))
    V_pred = predict(model, S, np.full_like(S, t_eval))
    print(f"Error at t={t_eval}")
    print(f"  MAE  : {np.mean(np.abs(V_pred-V_true)):.6f}")
    print(f"  RMSE : {np.sqrt(np.mean((V_pred-V_true)**2)):.6f}")
    print(f"  Max  : {np.max(np.abs(V_pred-V_true)):.6f}")