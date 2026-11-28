import numpy as np
import pandas as pd
from scipy.optimize import minimize
MARKETS={
  "IN":{"suffix":".NS","index":"^NSEI","rf":0.074,"days":248,"cur":"Rs "},
  "US":{"suffix":"","index":"SPY","rf":0.05,"days":252,"cur":"$"}}
def clean_ticker(t,suffix):
  t=t.upper().strip()
  if not t or t.startswith("^") or t.endswith((".NS",".BO")):
    return t
  return t+suffix
def get_data(tickers,market="IN",years=5):
  import yfinance as yf
  cfg=MARKETS[market]
  tickers=list(dict.fromkeys(clean_ticker(t,cfg["suffix"]) for t in tickers if t.strip()))
  px=yf.download(tickers+[cfg["index"]],period=f"{years}y",auto_adjust=True,progress=False)["Close"]
  bad=[t for t in tickers if t not in px.columns or px[t].isna().all()]
  if bad:
    print("No such company exists")
  tickers=[t for t in tickers if t not in bad]
  if len(tickers)<2:
    raise ValueError("Input atleast 2 tickers")
  px=px[tickers+[cfg["index"]]].dropna()
  rets=px.pct_change().dropna()
  return rets[tickers],rets[cfg["index"]],px[tickers].iloc[-1]
# for calculating the parameters of single_index_model
def single_index_stats(stock_rets,mkt):
  var_m=mkt.var()
  betas=stock_rets.apply(lambda s: s.cov(mkt)/var_m)
  alphas=stock_rets.mean()-betas*mkt.mean()
  resid=stock_rets-alphas-np.outer(mkt,betas)
  return betas,alphas,resid.var(),var_m
# calculates expected returns, cov matrix and betas
def estimate(stock_rets,mkt,rf,days,cov_model="single_index",mu_method="historical"):
  betas,alphas,resid_var,var_m=single_index_stats(stock_rets,mkt)
  if cov_model=='single_index':
    cov=(var_m*np.outer(betas,betas)+np.diag(resid_var.values))*days
  else:#calculates full cov matrix 
    cov=stock_rets.cov().values*days
  if mu_method=="capm":
    mu=rf+betas.values*(mkt.mean()*days-rf)
  else:# directly calaculating the mean from historical data
    mu=stock_rets.mean().values*days #.values gives you pandas series converted to numpy array
  return mu,cov,betas
# return the optimized weights
def optimize(mu,cov,rf,objective="max_sharpe",max_weight=1.0,allow_short=False):
  n=len(mu)
  if not allow_short and max_weight*n<1:
    raise ValueError(f"Weight too low for {n} stocks ")
  if objective=="max_sharpe" and mu.max()<=rf:
    print("No stock beats the risk-free rate")
    objective="min_variance"
  if objective=="min_variance":
    fun=lambda w: w@cov@w
  else:
    fun=lambda w:-(w @ mu -rf)/np.sqrt(w@cov @w) # why negative because we are using the  inbuilt minimize function for max(shrpe) we gotta min(-sharpe)
  lo=-max_weight if allow_short else 0.0
  res=minimize(fun,np.ones(n) /n,method="SLSQP",
               bounds=[(lo,max_weight)]*n,
               constraints={"type":"eq","fun":lambda w :w.sum()-1})# you must read about this scipy function its cool
  if not res.success:
    raise RuntimeError(f"optimizer failed")
  return res.x
# actually connects all he functions and return expected returns and risk for the portfolio after optimization
def run_optimizer(stock_rets,mkt,rf,days,objective="max_sharpe",cov_model="single_index",
                  mu_method="historical",max_weight=1.0,allow_short=False):
    mu,cov,betas=estimate(stock_rets,mkt,rf,days,cov_model,mu_method)
    w=optimize(mu,cov,rf,objective,max_weight,allow_short)
    ret,vol=w@mu,np.sqrt(w@cov@w)
    table=pd.DataFrame({"weight":w,"beta":betas.values,"exp_return":mu},
                       index=stock_rets.columns)
    return table,{"return":ret,"volitality":vol,"sharpe":(ret-rf)/vol} 
def build_port(tickers,amount=100000,market="IN",rf=None ,**kwargs):
  cfg=MARKETS[market]
  rf=cfg["rf"] if rf is None else rf
  stock_rets,mkt,last_px=get_data(tickers,market)
  table,stats=run_optimizer(stock_rets,mkt,rf,cfg["days"],**kwargs)
  table["price"]=last_px
  table["shares"]=np.floor(table["weight"]*amount/table["price"]).astype(int)
  table["invested"]=table["shares"]*table["price"]
  return table,stats,amount-table["invested"].sum()
def ask(prompt,default):
  return input(f"{prompt} [{default}]:").strip() or default

if __name__=="__main__":
  market=ask("Market :IN or US","IN").upper()
  cfg=MARKETS[market]
  tickers=input("Tickers seperated by commas ").split(",")
  amount=float(ask("Amount to invest","100000"))
  rf=float(ask("Risk free rate ",cfg["rf"]))
  objective=ask("Objective :max_shrpe or min_var","max_sharpe")
  cov_model=ask("Covariance model:single_index or sample","single_index")
  max_w=float(ask("Max weight per stock","0.4"))
  short=market=="US" and ask("Allow short selling y/n?","n").lower()=="y"
  table,stats,cash=build_port(tickers,amount,market,rf,objective=objective,cov_model=cov_model,max_weight=max_w,allow_short=short)
  print("OPTIMAL PORTFOLIO")
  print(table.round({"weight":3,"beta":2,"exp_return":3,"price":2,"invested":2}).to_string())
  print(f"Expected return:{stats['return']:.2%}")
  print(f"Volitality :{stats['volitality']:.2%}")
    


