"""Only evaluation of the registered band heads. No optimizer, fallback or model selection."""
import itertools
import numpy as np
import frozen
from sources import require


def backbone():
    # surface_m7_nnunet cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20,
    # plans.json, configurations.3d_fullres.architecture (Apache-2.0).
    import torch.nn as nn
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    return ResidualEncoderUNet(
        input_channels=1, num_classes=2, deep_supervision=False, n_stages=6,
        features_per_stage=[32,64,128,256,320,320], conv_op=nn.Conv3d,
        kernel_sizes=[[3,3,3]]*6, strides=[[1,1,1]]+[[2,2,2]]*5,
        n_blocks_per_stage=[1,3,4,6,6,6], n_conv_per_stage_decoder=[1]*5,
        conv_bias=True, norm_op=nn.InstanceNorm3d, norm_op_kwargs=dict(eps=1e-5, affine=True),
        dropout_op=None, dropout_op_kwargs=None, nonlin=nn.LeakyReLU, nonlin_kwargs=dict(inplace=True))


def load(path, version, device):
    import torch
    version1, adjust = frozen.nets()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    norm = checkpoint['norm']
    if version == 'v1':
        require(tuple(checkpoint['widths']) == (20,40,80,160,224) and norm['kind']=='z', 'bad V1')
        model = version1(tuple(checkpoint['widths']))
    elif version == 'v2':
        require(checkpoint.get('kind') == 'ajuste' and checkpoint.get('it', 0) > 0
                and checkpoint.get('horas', 0) > 0, 'not a trained Ajuste checkpoint')
        require(norm['kind']=='ct' and norm['lo'] < norm['hi'] and norm['std'] > 0
                and np.isfinite([norm[k] for k in ['lo','hi','std','mean']]).all(), 'bad norm')
        model = adjust(backbone(), norm)
    else:
        raise ValueError('unregistered version')
    model.load_state_dict(checkpoint['ema'], strict=True)
    return model.float().eval().to(device), norm, device, version


def predict(bundle, ct, m7):
    import torch
    model,norm,device,version = bundle
    require(ct.shape == m7.shape == (192,192,192), 'wrong model grid')
    x = np.stack([frozen.normalize(ct,norm), m7.astype('f4')*2-1])
    x = torch.from_numpy(x).float().to(device)
    h = np.hanning(130)[1:-1]
    gain = torch.tensor((h[:,None,None]*h[None,:,None]*h[None,None]+1e-3).astype('f4'), device=device)
    output = torch.zeros_like(x[0])
    weight = torch.zeros_like(output)
    kind = torch.device(device).type
    with torch.no_grad():
        for start in itertools.product((0,64), repeat=3):
            crop = tuple(slice(k,k+128) for k in start)
            with torch.autocast(kind, torch.float16 if kind=='cuda' else torch.bfloat16):
                band = model(x[(slice(None),)+crop][None])[0,0].float()
            output[crop] += (torch.sigmoid(band)*2-1)*gain
            weight[crop] += gain
    # Match the saved-map precision of evaluation/final.py and medir.py.
    band = (output/weight).cpu().numpy().astype('f2').astype('f4')
    require(np.isfinite(band).all(), 'non-finite prediction')
    threshold = {'v1':-.4, 'v2':-.2}[version]
    if version=='v1':
        return finish_v1(band,threshold)
    return frozen.cut(band,threshold)


# V1 evaluation/ridge2.py (MIT), r=3 as in final.py
from frozen import gf, mc
def across(T,m,s=.7):
    S=gf(T,s); g=np.gradient(S); idx=np.argwhere(m); h=np.empty((len(idx),3,3),np.float32)
    for i in range(3):
        q=np.gradient(g[i])
        for j in range(3): h[:,i,j]=q[j][m]
    w,v=np.linalg.eigh((h+h.transpose(0,2,1))/2); return S,idx,w,v

def finish_v1(T,lo,r=3.,s=.7):
    """T>lo without the valleys: voxels lower than both sides, across the sheet"""
    m=T>lo; S,idx,w,v=across(T,m,s); n=v[:,:,2]; a=mc(S,(idx+n*r).T,order=1,mode="nearest"); b=mc(S,(idx-n*r).T,order=1,mode="nearest"); val=(S[m]<a)&(S[m]<b)&(w[:,2]>0)&(w[:,2]>np.abs(w[:,0])*.5); o=m.copy(); o[tuple(idx[val].T)]=False; return o
