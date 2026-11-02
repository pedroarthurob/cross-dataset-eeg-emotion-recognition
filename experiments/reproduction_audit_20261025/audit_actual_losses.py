"""Execute the actual adaptation loss block on CPU, without optimizer steps.

AST extracts the block directly from main.py. Only CUDA device calls are
translated to CPU; this is a graph diagnostic, not another loss implementation.
Target labels are never loaded into the loss environment.
"""
import ast
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from audit_diagnostics import checkpoint_models, load_features
from utils import L2Distance, reset_grad

class CPU(ast.NodeTransformer):
    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant('cpu'), node) if node.value == 'cuda' else node
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if node.attr == 'cuda':
            node.attr = 'cpu'
        return node

def main():
    torch.set_num_threads(1)
    source = (ROOT / 'main.py').read_text()
    tree = ast.parse(source)
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                and ast.unparse(n.iter) == 'range(int(train_n))')
    stop = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='loss' for t in n.targets))
    block = ast.fix_missing_locations(CPU().visit(ast.Module(body=loop.body[:stop+1], type_ignores=[])))
    code = compile(block, str(ROOT/'main.py'), 'exec')
    path = ROOT/'diagnostics/reproduction/deap-to-seed-original-seed8-deap-recovered-v1/latest.pt'
    payload = torch.load(path, map_location='cpu', weights_only=False)
    xs, ys, _ = load_features('DEAP', label_directory=ROOT/'data/DEAP/recovered-labels-v1')
    xt, _, _ = load_features('SEED')
    order_s = np.random.RandomState(8).permutation(len(xs))
    order_t = np.random.RandomState(8).permutation(len(xt))
    terms = ['loss_Cls', 'loss_intra_f_s', 'loss_intra_f_t', 'loss_inter_f_s',
             'loss_inter_f_t', 'loss_cd_f', 'loss_cmd_f']
    reports=[]
    for trial in range(3):
        networks=checkpoint_models(path, 'cpu')
        for n in networks: n.train()
        params=[p for n in networks for p in n.parameters()]
        before=[p.detach().clone() for p in params]
        section=slice(trial*64,(trial+1)*64)
        env=dict(torch=torch,np=np,F=F,L2Distance=L2Distance,reset_grad=reset_grad,
                 G=networks[0],C1=networks[1],C2=networks[2],num_classes=2,i=0,
                 train_data_batch_s=xs[order_s[section]][None,:,:,None],
                 train_data_selected_batch_t=xt[order_t[section]][None,:,:,None],
                 train_label_batch_s=ys[order_s[section]][None,:],
                 **deepcopy(payload['state']))
        env['mean_dist_classifier_s']=torch.as_tensor(env['mean_dist_classifier_s']).float()
        for key,net in zip(('opt_g','opt_c1','opt_c2'),networks):
            env[key]=torch.optim.Adam(net.parameters())
        exec(code,env)
        record=dict(batch=trial,confident_targets=len(env['confident_feat_t']),terms={})
        for name in terms:
            value=env[name]
            active=isinstance(value,torch.Tensor) and value.requires_grad
            grads=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True) if active else []
            record['terms'][name]=dict(value=float(value),requires_grad=active,
                gradient_l2=float(sum((g.detach().square().sum() for g in grads if g is not None),torch.tensor(0.)).sqrt()))
        active_sum=sum(env[name] for name in terms if isinstance(env[name],torch.Tensor) and env[name].requires_grad)
        total_grads=torch.autograd.grad(env['loss'],params,retain_graph=True,allow_unused=True)
        active_grads=torch.autograd.grad(active_sum,params,allow_unused=True)
        record['max_gradient_difference_removing_constants']=max(
            float((a-b).abs().max()) for a,b in zip(total_grads,active_grads) if a is not None)
        assert record['max_gradient_difference_removing_constants'] == 0
        assert all(torch.equal(a,b) for a,b in zip(params,before))
        reports.append(record)
    output=dict(main_sha256=hashlib.sha256(source.encode()).hexdigest(),
                checkpoint=str(path),device='cpu',optimizer_steps=0,
                extraction='actual AST loss block, only CUDA calls translated to CPU',batches=reports)
    (ROOT/'diagnostics/investigation-20261025/actual-loss-graph.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':
    main()
