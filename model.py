import torch
from torch.nn import nn
import utils
import numpy as np

class PINN(nn.Module): #input stock price and time, output predicted option price
    def __init__(self,layers=None):
        super().__init__()
        if layers is None:
            layers=utils.LAYERS
        blocks=[]
        for i in range(len(layers)-1):
            blocks.append(nn.Linear(layers[i],layers[i+1]))
            if i<len(layers)-2:
                blocks.append(nn.Tanh())
        self.net=nn.Sequential(*blocks)
        self._xavier_init()
    def _xavier_init(self):
        for m in self.net:
            if isinstance(m,nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    def forward(self,S,t):
        return self.net(torch.cat([S,t],dim=1))
    
def residual(model,S,t):
    r=utils.R
    sigma=utils.SIGMA
    V=model(S,t)
    dV_dS=torch.autograd.grad(V,S,grad_outputs=torch.ones_like(V),create_graph=True, retain_graph=True)[0]
    dV_dt= torch.autograd.grad(V,t,grad_outputs=torch.ones_like(V),create_graph=True,retain_graph=True)[0]
    d2V_dS2=torch.autograd.grad(dV_dS,S,grad_outputs=torch.ones_like(dV_dS),create_graph=True,retain_graph=True)[0]
    return dV_dt+0.5*sigma**2*S**2*d2V_dS2+r*S*dV_dS-r*V #pde formula
def coefficients(model,S_np,t_scalar):
    S_t=torch.tensor(S_np.reshape(-1,1), dtype=torch.float32,requires_grad=True).to(utils.DEVICE)
    t_t=torch.tensor(np.full((len(S_np),1),t_scalar),dtype=torch.float32,requires_grad=True).to(utils.DEVICE)
    V=model(S_t,t_t)
    dV_dS=torch.autograd.grad(V,S_t,grad_outputs=torch.ones_like(V),create_graph=True, retain_graph=True)[0]
    dV_dt= torch.autograd.grad(V,t_t,grad_outputs=torch.ones_like(V),create_graph=True,retain_graph=True)[0]
    d2V_dS2=torch.autograd.grad(dV_dS,S_t,grad_outputs=torch.ones_like(dV_dS),create_graph=True,retain_graph=True)[0]
    def to_np(x):
        return x.detach().cpu().numpy().flatten()
    return to_np(dV_dS),to_np(d2V_dS2) ,to_np(dV_dt)

def loss(model,data): 
    res= residual(model,data['S_int'],data['t_int'])
    loss_pde=torch.mean(res**2)
    loss_ic=torch.mean((model(data['S_ter'],data['t_ter'])-data["V_ter"])**2)
    loss_bc=torch.mean((model(data['S_bc'],data["t_bc"])-data["V_bc"])**2)
    total=loss_pde+utils.LAMBDA_IC*loss_ic+utils.LAMBDA_BC*loss_bc
    return total, loss_pde,loss_ic,loss_bc
