import torch
import utils
from model import PINN, loss

def train(data):
    model=PINN().to(utils.DEVICE)
    opt=torch.optim.Adam(model.parameters(),lr=utils.LR)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=utils.LR_STEP,gamma=utils.LR_GAMMA)
    n_params=sum(p.numel() for p in model.parameters())
    print(f"Neural Network Architecture: {utils.LAYERS}")
    print(f"Parameters: {n_params}")
    print(f"Device: {utils.DEVICE}")
    print(f"{'Epoch':>8} {'Total': >10} {'PDE':>10} {'IC':>10} {'BC':>10} {'LR':>8}")
    past={"total":[],"pde":[],"ic":[],"bc":[]}
    for epoch in range(1, utils.EPOCHS+1):
        model.train()
        opt.zero_grad()
        l,l_pde,l_ic,l_bc=loss(model,data)
        l.backward()
        opt.step()
        scheduler.step()
        past['total'].append(l.item())
        past['pde'].append(l_pde.item())
        past['ic'].append(l_ic.item())
        past['bc'].append(l_bc.item())
        if epoch%utils.LOG_EVERY==0:
            lr= scheduler.get_last_lr()[0]
            print(f"{epoch:>8d}  {l.item():>10.2e}  {l_pde.item():>10.2e}  "
                  f"{l_ic.item():>10.2e}  {l_bc.item():>10.2e}  {lr:>8.1e}")
    
    print("Model Training Complete")
    return model,past