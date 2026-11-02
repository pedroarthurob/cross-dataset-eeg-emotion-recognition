from pathlib import Path
import numpy as np
import pickle as pickle
import os
import time
import math
import torch
from sklearn.preprocessing import normalize
from scipy.fftpack import fft,ifft
from scipy import signal
from scipy.io import loadmat, whosmat

class Data_Processor():
    def filter_signal(self, orig_signal, sampling_freq, low_freq, high_freq):
      fs=sampling_freq
      f1 = low_freq
      f2 = high_freq
      Wn = [f1*2/fs, f2*2/fs]
      N = 3
      a, b = signal.butter(N=N, Wn=Wn, btype='bandpass')   # Bandpass filtering
      filtered_signal = signal.filtfilt(a, b, orig_signal)
      return filtered_signal

    def Calculate_PSD_DE(self, data,sampling_rate,fs,fStart,fEnd):
        ####Calculate PSD and DE #####
        STFTN=sampling_rate
        window=int(data.shape[1]/fs)
        WindowPoints=fs*window

        fStartNum=np.zeros([len(fStart)],dtype=int)
        fEndNum=np.zeros([len(fEnd)],dtype=int)
        for i in range(0,len(fStart)):
            fStartNum[i]=int(fStart[i]/fs*STFTN)
            fEndNum[i]=int(fEnd[i]/fs*STFTN)

        n=data.shape[0]
        m=data.shape[1]

        PSD = torch.zeros([n,len(fStart)])
        DE = torch.zeros([n,len(fStart)])
        Hlength=window*fs
        Hwindow= np.array([0.5 - 0.5 * np.cos(2 * np.pi * n / (Hlength+1)) for n in range(1,Hlength+1)])
        Hwindow = torch.from_numpy(Hwindow)
        Hwindow=Hwindow.to('cuda')
        WindowPoints=fs*window

        for j in range(0,n):
            temp=data[j]
            Hdata=temp*Hwindow
            FFTdata=torch.fft.fft(Hdata,STFTN)
            magFFTdata=abs(FFTdata[0:int(STFTN/2)])
            for p in range(0,len(fStart)):
                E = 0
                for p0 in range(fStartNum[p]-1,fEndNum[p]):
                    E=E+magFFTdata[p0]*magFFTdata[p0]

                E = E/(fEndNum[p]-fStartNum[p]+1)
                PSD[j][p] = E
                DE[j][p] = math.log(100*E,2)

        PSD=PSD.flatten()
        DE=DE.flatten()
        return PSD, DE

    def Load_DEAP(self, SubjectList, window_size, step_size, output_dir=None):
      #5 frequency bands: delta, theta, alpha, beta, gamma
      fStart = [1,4,8,14,31]
      fEnd = [4,8,14,31,50]
      sampling_rate=128
      fs=128
      DataSeg_PSD_all_trials=torch.zeros((1,160)) #160=32 channels*5 frequency bands
      DataSeg_DE_all_trials=torch.zeros((1,160))
      labels_all_trials=torch.zeros((1,1))
      count=0
      data_path_DEAP = str(Path(__file__).resolve().parent / "data" / "DEAP") + "/"
      data_P_path_DEAP = str(Path(__file__).resolve().parent / "data" / "DEAP" / "preprocessed") + "/"
      if output_dir is not None:
          data_P_path_DEAP = str(Path(output_dir)) + "/"

      for sub in SubjectList:
          DataSeg_PSD_Each_Sub=torch.zeros((1,160))
          DataSeg_DE_Each_Sub=torch.zeros((1,160))
          labels_Each_Sub=torch.zeros((1,1))
          data_orig_Each_Sub=torch.zeros((1,32,window_size))
          count1=0
          with open(data_path_DEAP+'s' + sub + '.dat', 'rb') as file:
            print(file.name)
            subject = pickle.load(file, encoding='latin1')
            data=subject["data"]
            labels=subject["labels"]
            data=data[:,0:32,:]

            for i in range (0,40):    # loop over 40 trails
                    data_curr = data[i]
                    labels_curr = labels[i]
                    labels_curr=labels_curr[0]
                    labels_curr=labels_curr.reshape(1,1)
                    data_curr=data_curr[:,384:] #Remove first 3s
                    data_filtered_curr = data_curr
                    start = 0
                    #Convert to tensor
                    data_filtered_curr = torch.from_numpy(data_filtered_curr.copy())
                    data_filtered_curr=data_filtered_curr.to('cuda')
                    data_filtered_curr=data_filtered_curr.float()
                    labels_curr = torch.from_numpy(labels_curr)
                    labels_curr=labels_curr.to('cuda')
                    labels_curr=labels_curr.float()

                    while start + window_size < data_filtered_curr.shape[1]:
                        DataSeg_filtered_curr=data_filtered_curr[:,start : start + window_size]
                        DataSeg_orig_curr=data_curr[:,start : start + window_size]
                        DataSeg_orig_curr=DataSeg_orig_curr.reshape(1,DataSeg_orig_curr.shape[0],DataSeg_orig_curr.shape[1])
                        DataSeg_orig_curr = torch.from_numpy(DataSeg_orig_curr)
                        DataSeg_orig_curr=DataSeg_orig_curr.to('cuda')
                        DataSeg_orig_curr=DataSeg_orig_curr.float()
                        PSD_tmp,DE_tmp=self.Calculate_PSD_DE(DataSeg_filtered_curr,sampling_rate,fs,fStart,fEnd)
                        PSD_tmp=PSD_tmp.reshape(1,PSD_tmp.shape[0])
                        DE_tmp=DE_tmp.reshape(1,DE_tmp.shape[0])

                        if count==0:
                            DataSeg_PSD_all_trials=PSD_tmp
                            DataSeg_DE_all_trials=DE_tmp
                            labels_all_trials=labels_curr
                        else:
                            DataSeg_PSD_all_trials=torch.concatenate((DataSeg_PSD_all_trials,PSD_tmp), axis=0)
                            DataSeg_DE_all_trials=torch.concatenate((DataSeg_DE_all_trials,DE_tmp), axis=0)
                            labels_all_trials=torch.concatenate((labels_all_trials,labels_curr), axis=0)

                        if count1==0:
                            DataSeg_PSD_Each_Sub=PSD_tmp
                            DataSeg_DE_Each_Sub=DE_tmp
                            labels_Each_Sub=labels_curr
                            data_orig_Each_Sub=DataSeg_orig_curr
                        else:
                            DataSeg_PSD_Each_Sub=torch.concatenate((DataSeg_PSD_Each_Sub,PSD_tmp), axis=0)
                            DataSeg_DE_Each_Sub=torch.concatenate((DataSeg_DE_Each_Sub,DE_tmp), axis=0)
                            labels_Each_Sub=torch.concatenate((labels_Each_Sub,labels_curr), axis=0)
                            data_orig_Each_Sub=torch.concatenate((data_orig_Each_Sub,DataSeg_orig_curr), axis=0)
                        start = start + step_size
                        count=count+1
                        count1=count1+1

          DataSeg_PSD_Each_Sub_np=DataSeg_PSD_Each_Sub.detach().cpu().data.numpy()
          DataSeg_DE_Each_Sub_np=DataSeg_DE_Each_Sub.detach().cpu().data.numpy()
          labels_Each_Sub_np=labels_Each_Sub.detach().cpu().data.numpy()
          data_orig_Each_Sub_np=data_orig_Each_Sub.detach().cpu().data.numpy()
          np.save(data_P_path_DEAP+'PSD_sub_'+ sub + '.npy', DataSeg_PSD_Each_Sub_np)
          np.save(data_P_path_DEAP+'DE_sub_'+ sub + '.npy', DataSeg_DE_Each_Sub_np)
          np.save(data_P_path_DEAP+'labels_sub_'+ sub + '.npy', labels_Each_Sub_np)
          np.save(data_P_path_DEAP+'Data_Orig_sub_'+ sub + '.npy', data_orig_Each_Sub_np)

      return DataSeg_PSD_all_trials, DataSeg_DE_all_trials, labels_all_trials


    @torch.no_grad()
    def _calculate_seed_features(self, windows):
        """Compute a bounded batch; preserve the original SEED spectral formula.

        The original uses a 400-point Hann window but a 200-point FFT, and
        accumulates each frequency bin in order using float64. Keep those
        choices so this memory optimization does not redefine the features.
        """
        windows = windows.to(device='cuda', dtype=torch.float32)
        length = windows.shape[-1]
        hann = np.array([0.5 - 0.5 * np.cos(2 * np.pi * n / (length + 1))
                         for n in range(1, length + 1)])
        hann = torch.from_numpy(hann).to(device=windows.device)
        magnitude = torch.fft.fft(windows * hann, n=200, dim=-1)[..., :100].abs()
        energies = []
        for first, last in zip((1, 4, 8, 14, 31), (4, 8, 14, 31, 50)):
            energy = torch.zeros_like(magnitude[..., 0])
            for index in range(first - 1, last):
                energy = energy + magnitude[..., index] * magnitude[..., index]
            energies.append(energy / (last - first + 1))
        energy = torch.stack(energies, dim=-1).cpu().numpy()
        if not np.isfinite(energy).all() or (energy <= 0).any():
            raise ValueError('Energia SEED não positiva ou não finita.')
        psd = energy.reshape(len(windows), -1).astype(np.float32)
        de = (np.log(100 * energy) / math.log(2)).reshape(len(windows), -1).astype(np.float32)
        return psd, de

    def Load_SEED(self, SubjectList, sessionList, window_size, step_size,
                  output_dir=None, progress=None, batch_size=32, return_data=True):
        """Write SEED arrays to disk, keeping only a small batch on the GPU.

        Optional returned features/labels are CPU tensors. Preprocessing callers
        can disable the return to avoid retaining even these across subjects.
        """
        if window_size != 400 or step_size <= 0 or batch_size <= 0:
            raise ValueError('SEED exige janela 400, passo e lote positivos.')
        data_dir = Path(__file__).resolve().parent / 'data' / 'SEED'
        output = Path(output_dir) if output_dir is not None else data_dir / 'preprocessed'
        output.mkdir(parents=True, exist_ok=True)
        labels = loadmat(data_dir / 'label.mat')['label'][0] + 1
        keep_indices = [0, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25,
                        27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 52, 54, 58, 59, 60]
        returned = [[], [], []]
        for sub in SubjectList:
            sessions = []
            total = 0
            for session in sessionList:
                path = data_dir / f'{sub}_{session}.mat'
                variables = whosmat(path)
                if len(variables) != len(labels):
                    raise ValueError(f'Número inesperado de ensaios: {path}')
                trials = []
                for name, shape, _ in variables:
                    if len(shape) != 2 or shape[0] != 62:
                        raise ValueError(f'Formato inesperado: {path}, {name}, {shape}')
                    count = len(range(0, max(0, shape[1] - window_size), step_size))
                    trials.append((name, count))
                    total += count
                sessions.append((session, path, trials))
            if total == 0:
                raise ValueError(f'Participante {sub}: nenhuma janela disponível.')
            shapes = {'PSD': (total, 160), 'DE': (total, 160),
                      'labels': (total, 1), 'Data_Orig': (total, 32, window_size)}
            arrays = {}
            try:
                for name, shape in shapes.items():
                    arrays[name] = np.lib.format.open_memmap(
                        output / f'{name}_sub_{sub}.npy', mode='w+',
                        dtype=np.float32, shape=shape)
                completed = 0
                for session, path, trials in sessions:
                    print(path, flush=True)
                    for trial, (name, count) in enumerate(trials, 1):
                        # Loading a single trial bounds RAM use as well as VRAM.
                        loaded = loadmat(path, variable_names=[name])[name]
                        raw = loaded[keep_indices]
                        del loaded
                        filtered = self.filter_signal(raw, 200, 0.3, 50).astype(np.float32)
                        for offset in range(0, count, batch_size):
                            starts = range(offset * step_size,
                                           min(offset + batch_size, count) * step_size,
                                           step_size)
                            batch = np.stack([filtered[:, start:start + window_size]
                                              for start in starts])
                            psd, de = self._calculate_seed_features(torch.from_numpy(batch))
                            end = completed + len(batch)
                            arrays['PSD'][completed:end] = psd
                            arrays['DE'][completed:end] = de
                            arrays['labels'][completed:end, 0] = labels[trial - 1]
                            for row, start in enumerate(starts, completed):
                                arrays['Data_Orig'][row] = raw[:, start:start + window_size]
                            completed = end
                            if progress is not None:
                                progress(sub, session, trial, min(offset + len(batch), count),
                                         count, completed)
                        for array in arrays.values():
                            array.flush()
                        del raw, filtered
                if return_data:
                    for parts, name in zip(returned, ('PSD', 'DE', 'labels')):
                        parts.append(torch.from_numpy(np.array(arrays[name])))
            finally:
                for array in arrays.values():
                    array.flush()
                arrays.clear()
                # Release the last loop reference before the caller publishes files.
                if 'array' in locals():
                    del array
        if return_data:
            return tuple(torch.cat(parts) if parts else torch.empty((0, width))
                         for parts, width in zip(returned, (160, 160, 1)))
        return None
