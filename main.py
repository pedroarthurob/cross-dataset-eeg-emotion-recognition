import argparse
import sys
import numpy as np
import time
import math
import scipy
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.optim as optim
import statistics
import random
from scipy import signal
from sklearn.metrics import classification_report
from copy import deepcopy
from sklearn.metrics import confusion_matrix
import pandas as pd

from pathlib import Path
from model import Model,GradReverse,Feature,Predictor
from load_data import Load_Data
from prepare_data import Prepare_Data
from utils import L2Distance,reset_grad,discrepancy,create_mini_batches,create_mini_batches_T,add_gaussian_noise,Calculate_PSD_DE
from compute_clusters import Compute_Clusters
from adaptation_check import AdaptationCheck, target_batches


parser = argparse.ArgumentParser(description='SEED -> DEAP experiment and bounded adaptation check.')
parser.add_argument('--smoke-adaptation', action='store_true')
parser.add_argument('--reproduction-run', action='store_true')
parser.add_argument('--direction', choices=('seed-to-deap', 'deap-to-seed'), default='seed-to-deap')
parser.add_argument('--run-dir', default='diagnostics/reproduction/seed-to-deap-seed8')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--phase-audit', action='store_true', help='Preservar modelos e avaliações diagnósticas por fase.')
parser.add_argument('--deap-label-dir', help='Diretório explícito de rótulos DEAP derivados de metadados; preserva os originais.')
parser.add_argument('--seed-channel-order', choices=('native', 'deap'), default='native')
parser.add_argument('--seed-tta-input', choices=('filtered', 'legacy'), default='filtered',
                    help='SEED PC-TTA usa filtro contínuo; legacy reproduz a entrada bruta histórica.')
parser.add_argument('--adapt-classifiers', choices=('original', 'both'), default='original')
parser.add_argument('--entropy-threshold', type=float, default=0.9)
parser.add_argument('--source-subject', type=int, choices=range(1, 16), default=1)
parser.add_argument('--target-subject', type=int, choices=range(1, 33), default=1)
parser.add_argument('--max-batches', type=int, default=12)
parser.add_argument('--pretrain-epochs', type=int)
parser.add_argument('--cluster-epochs', type=int)
parser.add_argument('--adapt-epochs', type=int)
parser.add_argument('--selection-rounds', type=int)
parser.add_argument('--seed', type=int, default=8)
parser.add_argument('--output-dir', default='diagnostics/adaptation-smoke')
args = parser.parse_args()
if args.smoke_adaptation == args.reproduction_run:
    parser.error('Escolha --smoke-adaptation ou use reproduce.py --start para a execução completa.')
if args.pretrain_epochs is None:
    args.pretrain_epochs = 20 if args.reproduction_run else 60
if args.cluster_epochs is None:
    args.cluster_epochs = 10
if args.adapt_epochs is None:
    args.adapt_epochs = 10 if args.reproduction_run else 2
if args.selection_rounds is None:
    args.selection_rounds = 5 if args.reproduction_run else 2
if args.max_batches < 3 or min(args.pretrain_epochs, args.cluster_epochs, args.adapt_epochs, args.selection_rounds) < 1:
    parser.error('Use pelo menos 3 lotes e números positivos de épocas/rodadas.')
monitor = None
run = None
phase_audit = None

# Preprocessing is run separately with preprocess_deap.py and preprocess_seed.py.
subjectList_DEAP=[f'{i:02d}' for i in range(1,33)]
subjectList_SEED=[str(i) for i in range(1,16)]
if args.smoke_adaptation:
    subjectList_SEED = [str(args.source_subject)]
    subjectList_DEAP = [f'{args.target_subject:02d}']

#Load pre-processed data
load_data_obj=Load_Data()
deap_load_options = {'label_directory': args.deap_label_dir} if args.deap_label_dir else {}
DataSeg_PSD_all_trials_DEAP,DataSeg_DE_all_trials_DEAP,labels_all_trials_DEAP=load_data_obj.load_P_DEAP(subjectList_DEAP, **deap_load_options)
seed_load_options = {'channel_order': args.seed_channel_order} if args.seed_channel_order != 'native' else {}
DataSeg_PSD_all_trials_SEED,DataSeg_DE_all_trials_SEED,labels_all_trials_SEED=load_data_obj.load_P_SEED(subjectList_SEED, **seed_load_options)

#Prepare data
num_classes=2
batch_size=64
prepare_data_obj=Prepare_Data()
data_batch_DEAP,label_batch_DEAP=prepare_data_obj.Prepare_DEAP(DataSeg_PSD_all_trials_DEAP,DataSeg_DE_all_trials_DEAP,labels_all_trials_DEAP,batch_size,num_classes)
data_batch_SEED,label_batch_SEED=prepare_data_obj.Prepare_SEED(DataSeg_PSD_all_trials_SEED, DataSeg_DE_all_trials_SEED, labels_all_trials_SEED,batch_size,num_classes)

if args.smoke_adaptation:
    data_batch_DEAP = data_batch_DEAP[:args.max_batches]
    label_batch_DEAP = label_batch_DEAP[:args.max_batches]
    data_batch_SEED = data_batch_SEED[:args.max_batches]
    label_batch_SEED = label_batch_SEED[:args.max_batches]
    if min(len(data_batch_SEED), len(data_batch_DEAP)) < 3:
        raise ValueError('São necessários ao menos três lotes completos por dataset.')
    if not np.isfinite(data_batch_SEED).all() or not np.isfinite(data_batch_DEAP).all():
        raise ValueError('Características normalizadas não finitas.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

if args.reproduction_run:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

#SEED->DEAP
train_data_batch_s=data_batch_SEED
train_label_batch_s=label_batch_SEED
train_data_batch_t=data_batch_DEAP
train_label_batch_t=label_batch_DEAP
if args.direction == 'deap-to-seed':
    train_data_batch_s, train_label_batch_s = data_batch_DEAP, label_batch_DEAP
    train_data_batch_t, train_label_batch_t = data_batch_SEED, label_batch_SEED


'''
#DEAP->SEED
train_data_batch_s=data_batch_DEAP
train_label_batch_s=label_batch_DEAP
train_data_batch_t=data_batch_SEED
train_label_batch_t=label_batch_SEED
'''

#Pre-training
model=Model()
G = model.Generator()
G.to('cuda')
C1 = model.Classifier(num_classes)
C1.to('cuda')
C2 = model.Classifier(num_classes)
C2.to('cuda')

opt_g = optim.Adam(G.parameters(), lr=0.001, weight_decay=0.0005)
opt_c1 = optim.Adam(C1.parameters(), lr=0.001, weight_decay=0.0005)
opt_c2 = optim.Adam(C2.parameters(), lr=0.001, weight_decay=0.0005)
G.train()
C1.train()
C2.train()

torch.cuda.manual_seed(args.seed if args.reproduction_run else 1)
criterion = nn.CrossEntropyLoss().cuda()
all_loss_cls=[]
all_loss_dis=[]

if args.smoke_adaptation:
    monitor = AdaptationCheck(args)
    monitor.networks = [G, C1, C2]
    monitor.metrics['source_windows'] = int(train_data_batch_s.shape[0] * batch_size)
    monitor.metrics['target_windows'] = int(train_data_batch_t.shape[0] * batch_size)
    def report_failure(kind, error, traceback):
        monitor.fail(error)
        sys.__excepthook__(kind, error, traceback)
    sys.excepthook = report_failure

if args.reproduction_run:
    from reproduction_runtime import ExperimentRun
    run = ExperimentRun(args.run_dir, args, [G, C1, C2], [opt_g, opt_c1, opt_c2])
    if run.stage == 'complete':
        print(f'Execução já concluída: {run.directory / "results.json"}', flush=True)
        sys.exit(0)
    def reproduction_failure(kind, error, traceback):
        run.event('interrupted' if kind is KeyboardInterrupt else 'failed', message=str(error))
        print(f'Retome a partir do último checkpoint em {run.directory}.', flush=True)
        sys.__excepthook__(kind, error, traceback)
    sys.excepthook = reproduction_failure
    if args.phase_audit:
        from audit_diagnostics import PhaseAudit
        phase_audit = PhaseAudit(run.directory, [G, C1, C2], args.direction, args.deap_label_dir, args.seed_channel_order)
        phase_audit.record('initialized')

###Pre-training with source###
Epochs=args.pretrain_epochs if (args.smoke_adaptation or args.reproduction_run) else 20
pretrain_start = run.next_epoch if run and run.stage == 'pretraining' else 0
pretrain_epochs = range(pretrain_start, Epochs) if not run or run.stage == 'pretraining' else []
for epoch in pretrain_epochs:
    for i in range(train_data_batch_s.shape[0]):
        train_data_batch_tmp_s=train_data_batch_s[i]
        train_tensor_s = torch.from_numpy(train_data_batch_tmp_s)
        train_tensor_s=train_tensor_s.to('cuda')
        train_tensor_s=train_tensor_s.float()
        train_label_batch_tmp_s=train_label_batch_s[i]
        train_label_tmp_tensor_s = torch.from_numpy(train_label_batch_tmp_s)
        train_label_tmp_one_hot_s=torch.nn.functional.one_hot(train_label_tmp_tensor_s, num_classes) #No of class
        train_label_tmp_tensor_s=train_label_tmp_one_hot_s.to('cuda')
        train_label_tmp_tensor_s = train_label_tmp_tensor_s.to(torch.float)
        train_tensor_s=torch.swapaxes(train_tensor_s, 1, 2)
        reset_grad(opt_g,opt_c1,opt_c2)

        feat_s = G(train_tensor_s)
        output_C1, output_C1_prev = C1(feat_s)
        output_C2, output_C2_prev = C2(feat_s)
        loss_C1_s = F.cross_entropy(output_C1_prev, train_label_tmp_tensor_s)
        loss_C2_s = F.cross_entropy(output_C2_prev, train_label_tmp_tensor_s)
        loss_C1_C2_s=loss_C1_s+loss_C2_s

        groupdro_eta=1
        loss_cls= (groupdro_eta * loss_C1_C2_s).exp()
        Alpha_DIS=0.5
        loss_dis = discrepancy(output_C1_prev, output_C2_prev)
        loss=loss_cls + (Alpha_DIS * loss_dis)

        if run:
            run.record_loss('pretraining', loss)
        if monitor:
            monitor.record_step(loss, 'pretraining')
        loss.backward()
        if run:
            run.check_gradients()
        if monitor:
            monitor.check_gradients()
        #Adjust parameters of Feature Extractor(G), and Classifiers(C1, C2)
        opt_g.step()
        opt_c1.step()
        opt_c2.step()
        reset_grad(opt_g,opt_c1,opt_c2)

        loss_cls_tmp=loss_cls.detach().cpu().data.numpy()
        loss_dis_tmp=loss_dis.detach().cpu().data.numpy()
        if i%100==0:
            all_loss_cls.append(loss_cls_tmp)
            all_loss_dis.append(loss_dis_tmp)

        #print('Epoch: '+str(epoch+1))
        #print('Iteration:  '+str(i+1))
        #print('Loss')
        #print(loss)
    if monitor:
        print(f'Pré-treinamento: época {epoch+1}/{Epochs}, perda {float(loss.detach()):.6f}', flush=True)
    if run:
        run.save('pretraining', epoch + 1, {})
###Pre-training Ends###
if phase_audit and run.stage == 'pretraining':
    phase_audit.record('after_pretraining')

compute_clusters_obj=Compute_Clusters()
#Compute source clusters
if not run or run.stage == 'pretraining':
    all_centers_s= compute_clusters_obj.get_source_centers(G, C1, C2, train_data_batch_s, train_label_batch_s, num_classes)
    if run:
        run.save('source_clustering', 0, {'all_centers_s': all_centers_s})
elif run.stage == 'source_clustering':
    all_centers_s = run.state['all_centers_s']

Epochs=args.cluster_epochs if (args.smoke_adaptation or args.reproduction_run) else 10
all_loss_cls=[]
all_loss=[]

### Training With Cluster Loss ###
cluster_start = run.next_epoch if run and run.stage == 'source_clustering' else 0
cluster_epochs = range(cluster_start, Epochs) if not run or run.stage == 'source_clustering' else []
for epoch in cluster_epochs:
  for i in range(train_data_batch_s.shape[0]):
      train_data_batch_tmp_s=train_data_batch_s[i]
      train_tensor_s = torch.from_numpy(train_data_batch_tmp_s)
      train_tensor_s=train_tensor_s.to('cuda')
      train_tensor_s=train_tensor_s.float()
      train_label_batch_tmp_s=train_label_batch_s[i]
      train_label_tmp_tensor_s = torch.from_numpy(train_label_batch_tmp_s)
      train_label_tmp_one_hot_s=torch.nn.functional.one_hot(train_label_tmp_tensor_s, num_classes)
      train_label_tmp_tensor_s=train_label_tmp_one_hot_s.to('cuda')
      train_label_tmp_tensor_s = train_label_tmp_tensor_s.to(torch.float)

      centers_tmp_s=all_centers_s
      centers_tmp_s = torch.from_numpy(centers_tmp_s)
      centers_tmp_s=centers_tmp_s.to('cuda')
      centers_tensor_s = centers_tmp_s.to(torch.float)
      train_tensor_s=torch.swapaxes(train_tensor_s, 1, 2)
      reset_grad(opt_g,opt_c1,opt_c2)

      feat_s = G(train_tensor_s)
      output_C1_s, output_C1_prev_s = C1(feat_s)
      output_C2_s, output_C2_prev_s = C2(feat_s)
      output_C1_C2_prev_s=(output_C1_prev_s+output_C2_prev_s)/2
      loss_C1_C2_s=F.cross_entropy(output_C1_C2_prev_s, train_label_tmp_tensor_s)

      #loss_intra: cluster-compacting loss
      #loss_inter: cluster-separating loss
      loss_cs = 0
      loss_intra = 0
      loss_inter = 0
      lr_cs=0.01

      for l in range(num_classes):
          label_batch_s=train_label_tmp_tensor_s.data.max(1)[1]
          _idx_s=torch.where(label_batch_s==l)
          _feat_s=feat_s[_idx_s]
          if _feat_s.shape[0]!=0:
              m_feat_s = torch.mean(_feat_s, dim=0)
              m_feat_s=m_feat_s.to('cuda')
              delta_cs_l = centers_tensor_s[l] - m_feat_s
              delta_cs_l_np = delta_cs_l.cpu().detach().numpy()
              all_centers_s[l] = all_centers_s[l] - lr_cs * delta_cs_l_np
              loss_cs_l = L2Distance(m_feat_s, centers_tensor_s[l])
              loss_cs += loss_cs_l

              bs_ = _feat_s.shape[0]
              cl_feat_s = centers_tensor_s[l].repeat((bs_, 1))
              cl_feat_s=cl_feat_s.to('cuda')
              loss_intra_l = L2Distance(_feat_s, cl_feat_s, dim=1) / bs_
              loss_intra += loss_intra_l

      THR_M= 50
      c_inter=0
      for m in range(num_classes - 1):
          for n in range(m + 1, num_classes):
              c_m=torch.count_nonzero(centers_tensor_s[m])
              c_n=torch.count_nonzero(centers_tensor_s[n])
              if c_m!=0 and c_n!=0:
                    loss_inter_mn = torch.max(THR_M - L2Distance(centers_tensor_s[m], centers_tensor_s[n]),
                                              torch.FloatTensor([0]).cuda()).squeeze()
                    loss_inter += loss_inter_mn
                    c_inter=c_inter+1
      if c_inter!=0:
          loss_inter = loss_inter / c_inter

      loss_intra = loss_intra / num_classes
      Gamma_INTER= 0.1
      Gamma_INTRA= 0.1
      loss = loss_C1_C2_s +  (loss_intra * Gamma_INTRA) + (loss_inter * Gamma_INTER)

      reset_grad(opt_g,opt_c1,opt_c2)
      if run:
          run.record_loss('source_clustering', loss)
      if monitor:
          monitor.record_step(loss, 'source_clustering')
      loss.backward()
      if run:
          run.check_gradients()
      if monitor:
          monitor.check_gradients()
      opt_g.step()
      opt_c1.step()
      opt_c2.step()

      loss_cls_tmp=loss_C1_C2_s.detach().cpu().data.numpy()
      loss_tmp=loss.detach().cpu().data.numpy()
      if i%100==0:
          all_loss_cls.append(loss_cls_tmp)
          all_loss.append(loss_tmp)

      #print('Epoch: '+str(epoch+1))
      #print('Iteration:  '+str(i+1))
      #print(loss)
  if monitor:
      print(f'Agrupamento SEED: época {epoch+1}/{Epochs}, perda {float(loss.detach()):.6f}', flush=True)
  if run:
      run.save('source_clustering', epoch + 1, {'all_centers_s': all_centers_s})
### Training With Cluster Loss Ends ###
if phase_audit and run.stage == 'source_clustering':
    phase_audit.record('after_source_clustering')

if not run or run.stage == 'source_clustering':
    #Compute source clusters
    all_centers_s= compute_clusters_obj.get_source_centers(G, C1, C2, train_data_batch_s, train_label_batch_s, num_classes)

    #Compute intra-cluster distance (mean and std) and classifier discrepancy (mean and std)
    mean_dist_classifier_s, std_dist_classifier_s, mean_dist_feat_s, all_mean_dist_feat_s, all_std_dist_feat_s= compute_clusters_obj.get_mean_dist(G, C1, C2, train_data_batch_s, train_label_batch_s, all_centers_s,num_classes)

    if monitor:
        monitor.baseline([G, C1, C2], [opt_g, opt_c1, opt_c2], train_data_batch_t, train_label_batch_t)

    #Compute target clusters
    all_centers_t = compute_clusters_obj.get_target_centers(G, C1, C2, train_data_batch_t, all_centers_s, mean_dist_classifier_s, mean_dist_feat_s, all_mean_dist_feat_s,num_classes)

    #Compute average clusters
    centers=np.empty((all_centers_s.shape[0],all_centers_s.shape[1]))
    for l in range(num_classes):
        centers[l]=(all_centers_s[l]+all_centers_t[l])/2

    if run:
        if phase_audit:
            phase_audit.record('after_target_statistics')
        run.save('adaptation', 0, {
            'all_centers_s': all_centers_s, 'all_centers_t': all_centers_t, 'centers': centers,
            'mean_dist_classifier_s': mean_dist_classifier_s,
            'mean_dist_feat_s': mean_dist_feat_s, 'all_mean_dist_feat_s': all_mean_dist_feat_s,
            'all_std_dist_feat_s': all_std_dist_feat_s,
            'selection_centers_s': np.array(all_centers_s, copy=True),
            'round': 0, 'selection_done': False,
            'remaining_batches': train_data_batch_t})

if run:
    for key in ('all_centers_s', 'all_centers_t', 'centers', 'mean_dist_classifier_s',
                'mean_dist_feat_s', 'all_mean_dist_feat_s', 'all_std_dist_feat_s'):
        globals()[key] = run.state[key]
    raw_statistics = {key: np.array(run.state[key], copy=True) for key in
                      ('mean_dist_classifier_s', 'mean_dist_feat_s',
                       'all_mean_dist_feat_s', 'all_std_dist_feat_s', 'selection_centers_s')}

###Domain Adaptation###
Epochs=args.adapt_epochs if (args.smoke_adaptation or args.reproduction_run) else 10
mean_dist_classifier_s=torch.from_numpy(mean_dist_classifier_s)
mean_dist_classifier_s=mean_dist_classifier_s.to('cuda')
mean_dist_classifier_s = mean_dist_classifier_s.to(torch.float)
mean_dist_classifier_s=mean_dist_classifier_s
mean_dist_feat_s = torch.from_numpy(mean_dist_feat_s)
mean_dist_feat_s=mean_dist_feat_s.to('cuda')
mean_dist_feat_s = mean_dist_feat_s.to(torch.float)
mean_dist_feat_s=mean_dist_feat_s+1

all_mean_dist_feat_s = torch.from_numpy(all_mean_dist_feat_s)
all_mean_dist_feat_s=all_mean_dist_feat_s.to('cuda')
all_mean_dist_feat_s = all_mean_dist_feat_s.to(torch.float)
all_std_dist_feat_s = torch.from_numpy(all_std_dist_feat_s)
all_std_dist_feat_s=all_std_dist_feat_s.to('cuda')
all_std_dist_feat_s = all_std_dist_feat_s.to(torch.float)
all_centers_s_tmp = torch.from_numpy(run.state['selection_centers_s'] if run else all_centers_s)
all_centers_s_tmp=all_centers_s_tmp.to('cuda')
all_centers_s_tmp = all_centers_s_tmp.to(torch.float)

all_mean_dist_feat_s[0]=all_mean_dist_feat_s[0]+1
all_mean_dist_feat_s[1]=all_mean_dist_feat_s[1]+1
all_loss_cls=[]
all_loss=[]
train_data_not_selected_batch_t=run.state['remaining_batches'] if run else train_data_batch_t
count_selection=args.selection_rounds if (args.smoke_adaptation or args.reproduction_run) else 5

#Target selection for training based on similarity with source
#Gradual Proximity-guided Target Data Selection(GPTDS)
start_round = int(run.state['round']) if run else 0
rounds = range(start_round, count_selection) if not run or run.stage == 'adaptation' else []
for cc in rounds:
    reuse_selection = bool(run and cc == start_round and run.state.get('selection_done'))
    if len(train_data_not_selected_batch_t) > 0 or reuse_selection:
        if reuse_selection:
            train_data_selected_batch_t = run.state['selected_batches']
        else:
            train_selected_t=[]
            train_not_selected_t=[]
            for i in range(len(train_data_not_selected_batch_t)):
                train_tmp_t=train_data_not_selected_batch_t[i]
                train_tmp_t = torch.from_numpy(train_tmp_t)
                train_tmp_t=train_tmp_t.to('cuda')
                train_tmp_t=train_tmp_t.float()

                feat_t = G(train_tmp_t)
                output_C1_t, output_C1_prev_t = C1(feat_t)
                output_C2_t, output_C2_prev_t = C2(feat_t)
                output_C1_C2_t= (output_C1_t+output_C2_t)/2
                max_pred_val_t,max_pred_idx_t=torch.max(output_C1_C2_t,1)

                for l in range(num_classes):
                      _idx_t=torch.where(max_pred_idx_t==l)
                      _feat_t=feat_t[_idx_t]
                      _train_tmp_t=train_tmp_t[_idx_t]
                      jj=0
                      for ii in range(_feat_t.shape[0]):
                            #Take target samples that have distance < (mean distance + (std/2))
                            if (L2Distance(all_centers_s_tmp[l], _feat_t[ii]) < (all_mean_dist_feat_s[l]+(all_std_dist_feat_s[l]/2))):
                                train_selected_t.append(_train_tmp_t[ii].detach().cpu().data.numpy())
                                jj=jj+1
                            else:
                              train_not_selected_t.append(_train_tmp_t[ii].detach().cpu().data.numpy())

            if monitor:
                monitor.selection(len(train_selected_t), len(train_not_selected_t), batch_size)
            train_selected_t_np = np.array(train_selected_t)
            train_not_selected_t_np=np.array(train_not_selected_t)

            # Keep the selected remainder instead of silently skipping adaptation.
            # A final singleton is merged into the preceding batch for BatchNorm.
            train_data_selected_batch_t = target_batches(train_selected_t_np, batch_size)
            train_data_not_selected_batch_t = target_batches(train_not_selected_t_np, batch_size)
        train_n=min(train_data_batch_s.shape[0],len(train_data_selected_batch_t))

        if run:
            run.event('selection', round=cc, selected=sum(map(len, train_data_selected_batch_t)),
                      remaining=sum(map(len, train_data_not_selected_batch_t)), batches=int(train_n))
        if phase_audit:
            phase_audit.record(f'after_selection_round_{cc + 1}')
        #### Training with final loss function #####
        adapt_start = run.next_epoch if reuse_selection else 0
        for epoch in range(adapt_start, Epochs):
            for i in range(int(train_n)):
                train_data_batch_tmp_s=train_data_batch_s[i]
                train_data_batch_tmp_t=train_data_selected_batch_t[i]
                train_tensor_s = torch.from_numpy(train_data_batch_tmp_s)
                train_tensor_t = torch.from_numpy(train_data_batch_tmp_t)
                train_tensor_s=train_tensor_s.to('cuda')
                train_tensor_t=train_tensor_t.to('cuda')
                train_tensor_s=train_tensor_s.float()
                train_tensor_t=train_tensor_t.float()
                train_label_batch_tmp_s=train_label_batch_s[i]
                train_label_tmp_tensor_s = torch.from_numpy(train_label_batch_tmp_s)
                train_label_tmp_one_hot_s=torch.nn.functional.one_hot(train_label_tmp_tensor_s, num_classes)
                train_label_tmp_tensor_s=train_label_tmp_one_hot_s.to('cuda')
                train_label_tmp_tensor_s = train_label_tmp_tensor_s.to(torch.float)

                centers_tmp_s=all_centers_s
                centers_tmp_t=all_centers_t
                centers_tmp=centers
                centers_tmp_s = torch.from_numpy(centers_tmp_s)
                centers_tmp_s=centers_tmp_s.to('cuda')
                centers_tmp_t = torch.from_numpy(centers_tmp_t)
                centers_tmp_t=centers_tmp_t.to('cuda')
                centers_tmp = torch.from_numpy(centers_tmp)
                centers_tmp=centers_tmp.to('cuda')
                centers_tensor_s = centers_tmp_s.to(torch.float)
                centers_tensor_t = centers_tmp_t.to(torch.float)
                centers_tensor = centers_tmp.to(torch.float)
                train_tensor_s=torch.swapaxes(train_tensor_s, 1, 2)
                train_tensor_t=torch.swapaxes(train_tensor_t, 1, 2)
                reset_grad(opt_g,opt_c1,opt_c2)

                feat_s = G(train_tensor_s)
                output_C1_s, output_C1_prev_s = C1(feat_s)
                output_C2_s, output_C2_prev_s = C2(feat_s)
                output_C1_C2_prev_s=(output_C1_prev_s+output_C2_prev_s)/2
                loss_Cls = F.cross_entropy(output_C1_C2_prev_s, train_label_tmp_tensor_s)  #Classification Loss

                feat_t = G(train_tensor_t)
                output_C1_t, output_C1_prev_t = C1(feat_t)
                output_C2_t, output_C2_prev_t = C2(feat_t)
                output_C1_C2_t= (output_C1_t+output_C2_t)/2

                max_pred_val_t,max_pred_idx_t=torch.max(output_C1_C2_t,1)
                confident_pred_idx_t=torch.where(max_pred_val_t>0.99)
                confident_pred_class_t=max_pred_idx_t[confident_pred_idx_t]
                confident_pred_output_t=max_pred_val_t[confident_pred_idx_t]
                confident_feat_t=feat_t[confident_pred_idx_t]
                confident_C1_t=output_C1_prev_t[confident_pred_idx_t]
                confident_C2_t=output_C2_prev_t[confident_pred_idx_t]
                jj=0

                for ii in range(confident_feat_t.shape[0]):
                    if ((L2Distance(confident_C1_t[ii], confident_C2_t[ii])<mean_dist_classifier_s)):
                        confident_pred_class_t[jj]=confident_pred_class_t[ii]
                        confident_pred_output_t[jj]=confident_pred_output_t[ii]
                        confident_feat_t[jj]=confident_feat_t[ii]
                        confident_C1_t[jj]=confident_C1_t[ii]
                        confident_C2_t[jj]=confident_C2_t[ii]
                        jj=jj+1
                confident_pred_class_t=confident_pred_class_t[0:jj]
                confident_pred_output_t=confident_pred_output_t[0:jj]
                confident_feat_t=confident_feat_t[0:jj]
                confident_C1_t=confident_C1_t[0:jj]
                confident_C2_t=confident_C2_t[0:jj]

                loss_intra_t = 0
                loss_inter_t = 0
                loss_intra_s = 0
                loss_inter_s = 0
                loss_cd=0
                loss_cmd = 0
                lr_cs=0.01
                lr_c=0.01
                pesudo_label_nums=torch.zeros(num_classes)
                tmp_centers_t=torch.zeros(num_classes, feat_t.shape[1])
                pesudo_label_nums=pesudo_label_nums.to('cuda')
                tmp_centers_t=tmp_centers_t.to('cuda')

                #Calculate cluster-compacting loss for target
                for l in range(num_classes):
                    _idx_t=torch.where(confident_pred_class_t==l)
                    _feat_t=confident_feat_t[_idx_t]
                    '''
                    jj=0
                    for ii in range(_feat_t.shape[0]):
                        if ((L2Distance(centers_tensor[l], _feat_t[ii]) < all_mean_dist_feat_s[l])):
                            _feat_t[jj]=_feat_t[ii]
                            jj=jj+1
                    _feat_t=_feat_t[0:jj]
                    '''
                    pesudo_label_nums[l]=_feat_t.shape[0]

                    if _feat_t.shape[0]!=0:
                        m_feat_t = torch.mean(_feat_t, dim=0)
                        tmp_centers_t[l] = m_feat_t
                        m_feat_t=m_feat_t.to('cuda')
                        delta_cs_l_t = centers_tensor_t[l] - m_feat_t
                        delta_cs_l_t = delta_cs_l_t.cpu().detach().numpy()
                        all_centers_t[l] = all_centers_t[l] - lr_cs * delta_cs_l_t
                        all_centers_tensor_t = torch.from_numpy(all_centers_t)
                        all_centers_tensor_t=all_centers_tensor_t.to('cuda')
                        all_centers_tensor_t = all_centers_tensor_t.to(torch.float)

                        bs_ = _feat_t.shape[0]
                        cl_feat_t = all_centers_tensor_t[l].repeat((bs_, 1))
                        cl_feat_t=cl_feat_t.to('cuda')
                        loss_intra_l_t = L2Distance(_feat_t, cl_feat_t, dim=1) / bs_
                        loss_intra_t += loss_intra_l_t
                loss_intra_t = loss_intra_t / num_classes

                true_label_nums=torch.zeros(num_classes)
                tmp_centers_s=torch.zeros(num_classes, feat_s.shape[1])
                true_label_nums=true_label_nums.to('cuda')
                tmp_centers_s=tmp_centers_s.to('cuda')

                #Calculate cluster-compacting loss for source
                for l in range(num_classes):
                    label_batch_s=train_label_tmp_tensor_s.data.max(1)[1]
                    _idx_s=torch.where(label_batch_s==l)
                    _feat_s=feat_s[_idx_s]
                    true_label_nums[l]=_feat_s.shape[0]
                    if _feat_s.shape[0]!=0:
                        m_feat_s = torch.mean(_feat_s, dim=0)
                        tmp_centers_s[l] = m_feat_s
                        m_feat_s=m_feat_s.to('cuda')
                        delta_cs_l = centers_tensor_s[l] - m_feat_s
                        delta_cs_l_np = delta_cs_l.cpu().detach().numpy()
                        all_centers_s[l] = all_centers_s[l] - lr_cs * delta_cs_l_np
                        all_centers_tensor_s = torch.from_numpy(all_centers_s)
                        all_centers_tensor_s=all_centers_tensor_s.to('cuda')
                        all_centers_tensor_s = all_centers_tensor_s.to(torch.float)

                        bs_ = _feat_s.shape[0]
                        cl_feat_s = all_centers_tensor_s[l].repeat((bs_, 1))
                        cl_feat_s=cl_feat_s.to('cuda')
                        loss_intra_l_s = L2Distance(_feat_s, cl_feat_s, dim=1) / bs_
                        loss_intra_s += loss_intra_l_s
                loss_intra_s = loss_intra_s / num_classes


                all_centers_tensor_t = torch.from_numpy(all_centers_t)
                all_centers_tensor_t=all_centers_tensor_t.to('cuda')
                all_centers_tensor_t = all_centers_tensor_t.to(torch.float)

                THR_M= 50
                c_inter=0

                #Calculate cluster-separating loss for target
                for m in range(num_classes - 1):
                    for n in range(m + 1, num_classes):
                        c_m=torch.count_nonzero(all_centers_tensor_t[m])
                        c_n=torch.count_nonzero(all_centers_tensor_t[n])
                        if c_m!=0 and c_n!=0:
                            loss_inter_mn_t = torch.max(THR_M - L2Distance(all_centers_tensor_t[m], all_centers_tensor_t[n]),
                                                      torch.FloatTensor([0]).cuda()).squeeze()
                            loss_inter_t += loss_inter_mn_t
                            c_inter=c_inter+1

                if c_inter!=0:
                  loss_inter_t = loss_inter_t / c_inter

                #Calculate cluster-separating loss for source
                for m in range(num_classes - 1):
                    for n in range(m + 1, num_classes):
                        c_m=torch.count_nonzero(all_centers_tensor_s[m])
                        c_n=torch.count_nonzero(all_centers_tensor_s[n])
                        if c_m!=0 and c_n!=0:
                              loss_inter_mn = torch.max(THR_M - L2Distance(all_centers_tensor_s[m], all_centers_tensor_s[n]),
                                                        torch.FloatTensor([0]).cuda()).squeeze()
                              loss_inter_s += loss_inter_mn
                              c_inter=c_inter+1
                if c_inter!=0:
                    loss_inter_s = loss_inter_s / c_inter

                #Calculate inter-domain cluster discrepancy loss
                for l in range(num_classes):
                    loss_cd_l = L2Distance(all_centers_tensor_s[l], all_centers_tensor_t[l])
                    loss_cd += loss_cd_l
                loss_cd=loss_cd/num_classes

                centers_tensor = torch.from_numpy(centers)
                centers_tensor=centers_tensor.to('cuda')
                centers_tensor = centers_tensor.to(torch.float)

                #Calculate running combined loss
                for l in range(num_classes):
                        tmp_centers_sl = tmp_centers_s[l]
                        tmp_centers_tl = tmp_centers_t[l]
                        if pesudo_label_nums[l]>0 and true_label_nums[l]>0:
                            m_centers_stl = (pesudo_label_nums[l] * tmp_centers_tl + true_label_nums[l] * tmp_centers_sl) / (pesudo_label_nums[l] + true_label_nums[l])
                        else:
                            m_centers_stl= (tmp_centers_tl+tmp_centers_sl)/2
                        delta_l = centers_tensor[l] - m_centers_stl
                        delta_l_np = delta_l.cpu().detach().numpy()
                        centers[l] = centers[l] - lr_c * delta_l_np
                        centers_tensor = torch.from_numpy(centers)
                        centers_tensor=centers_tensor.to('cuda')
                        centers_tensor = centers_tensor.to(torch.float)

                        loss_cl = L2Distance(m_centers_stl, centers_tensor[l])
                        loss_cmd += loss_cl
                loss_cmd=loss_cmd/num_classes

                BETA_INTER= 0.1
                BETA_INTRA= 0.1
                BETA_CD= 0.5
                BETA_CMD= 0.1

                loss_intra_f_s=(loss_intra_s * BETA_INTRA) #cluster-compacting loss for source
                loss_inter_f_s=(loss_inter_s * BETA_INTER) #cluster-separating loss for source
                loss_intra_f_t=(loss_intra_t * BETA_INTRA)  #cluster-compacting loss for target
                loss_inter_f_t=(loss_inter_t * BETA_INTER) #cluster-separating loss for target
                loss_cd_f= (loss_cd * BETA_CD)  # inter-domain cluster discrepancy loss
                loss_cmd_f= (loss_cmd * BETA_CMD)  #running combined loss
                loss = loss_Cls + loss_intra_f_t + loss_inter_f_t +  loss_intra_f_s + loss_inter_f_s + loss_cd_f + loss_cmd_f

                loss_cls_tmp=loss_Cls.detach().cpu().data.numpy()
                loss_tmp=loss.detach().cpu().data.numpy()
                if i%100==0:
                    all_loss_cls.append(loss_cls_tmp)
                    all_loss.append(loss_tmp)

                reset_grad(opt_g,opt_c1,opt_c2)
                if run:
                    run.record_loss('adaptation', loss, target_features=feat_t,
                                    confident_target=int(len(confident_feat_t)))
                if monitor:
                    monitor.record_step(loss, 'adaptation', feat_t, len(confident_feat_t))
                loss.backward()
                if run:
                    run.check_gradients()
                if monitor:
                    monitor.check_gradients()
                opt_g.step()
                opt_c1.step()
                if run and args.adapt_classifiers == 'both':
                    opt_c2.step()
                #print('Epoch: '+str(epoch+1))
                #print('Iteration:  '+str(i+1))
                #print(loss)
            if run:
                state = {**raw_statistics, 'all_centers_s': all_centers_s,
                         'all_centers_t': all_centers_t, 'centers': centers,
                         'remaining_batches': train_data_not_selected_batch_t,
                         'selected_batches': train_data_selected_batch_t,
                         'round': cc, 'selection_done': True}
                run.save('adaptation', epoch + 1, state)
        if run:
            state = {**raw_statistics, 'all_centers_s': all_centers_s,
                     'all_centers_t': all_centers_t, 'centers': centers,
                     'remaining_batches': train_data_not_selected_batch_t,
                     'round': cc + 1, 'selection_done': False}
            run.save('adaptation', 0, state)
            if phase_audit:
                phase_audit.record(f'after_adaptation_round_{cc + 1}')
        if monitor:
            print(f'Rodada de adaptação {cc+1}/{count_selection}: {int(train_n) * Epochs} passos.', flush=True)
###Domain Adaptation Ends###

if monitor:
    success = monitor.finish([G, C1, C2], [opt_g, opt_c1, opt_c2],
                             train_data_batch_t, train_label_batch_t,
                             compute_clusters_obj.target_center_counts)
    sys.exit(0 if success else 2)


if run:
    import json
    from transfer_evaluation import evaluate_dataset
    if run.stage == 'adaptation':
        run.save('evaluation', 0, run.state)
    target_dataset = 'DEAP' if args.direction == 'seed-to-deap' else 'SEED'
    subjects = subjectList_DEAP if target_dataset == 'DEAP' else subjectList_SEED
    directory = Path(__file__).resolve().parent / 'data' / target_dataset / 'preprocessed'
    label_options = {'label_directory': Path(args.deap_label_dir)} if args.deap_label_dir and target_dataset == 'DEAP' else {}
    if args.seed_channel_order != 'native' and target_dataset == 'SEED':
        label_options['seed_channel_order'] = args.seed_channel_order
    if target_dataset == 'SEED' and args.seed_tta_input == 'filtered':
        from audit_seed_tta import cache_filtered_windows
        filtered_raw = run.directory / 'filtered-seed-signals'
        cache_filtered_windows(subjects, filtered_raw)
        label_options['raw_directory'] = filtered_raw
    results = evaluate_dataset([G, C1, C2], target_dataset, directory, subjects,
                               float(np.asarray(run.state['mean_dist_classifier_s'])),
                               entropy_threshold=args.entropy_threshold,
                               progress=lambda record: run.event('evaluation_subject', **record), **label_options)
    results['direction'] = args.direction
    results['adapt_classifiers'] = args.adapt_classifiers
    results['training_steps'] = run.steps
    results['target_gradient_confirmed'] = run.target_gradient_confirmed
    results['protocol'] = 'transductive_all_target_subjects'
    results['deap_label_directory'] = args.deap_label_dir
    results['seed_channel_order'] = args.seed_channel_order
    results['seed_tta_input'] = args.seed_tta_input if target_dataset == 'SEED' else 'preprocessed_deap'
    (run.directory / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    run.save('complete', 0, run.state)
    run.event('complete', accuracy=results['with_pc_tta']['accuracy'],
              subject_mean_accuracy=results['subject_mean_accuracy'])
    sys.exit(0)

