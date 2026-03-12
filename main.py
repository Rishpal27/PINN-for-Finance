import torch
import numpy as np
import utils
from model_train import train
TICKER = "TSLA"
torch.manual_seed(42)
np.random.seed(42)
market = utils.fetch_market_params(ticker=TICKER, period="1y")
utils.plot_historical_prices(market["prices"], ticker=TICKER)
data = utils.training_points()
model, history = train(data)
utils.print_error_summary(model)
utils.plot_option_prices(model, ticker=TICKER)
utils.plot_loss_curves(history)
utils.plot_greeks(model, ticker=TICKER)
