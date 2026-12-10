"""Prospective C-Tied; historical v2 source is imported, not modified."""
import torch

def exact_alias_groups(state):
    by_device={}
    for key,t in state.items():
        if not isinstance(t,torch.Tensor) or t.layout != torch.strided or t.device.type != 'cpu':
            raise ValueError(f'unsupported state entry: {key}')
        st=t.untyped_storage()
        if not st.nbytes():
            continue
        start=st.data_ptr()
        if start<=0:
            raise ValueError(f'unobservable storage: {key}')
        groups=by_device.setdefault(str(t.device),{})
        groups.setdefault(start,[]).append((key,t,st.nbytes()))
    alias=[]
    for stores in by_device.values():
        previous_end=-1
        for start, grouped in sorted(stores.items()):
            ends={start+size for _,_,size in grouped}
            if len(ends)!=1 or start<previous_end:
                raise ValueError('overlapping or non-identical shared storage allocations')
            previous_end=ends.pop()
            if len(grouped)<2:
                continue
            def signature(t):
                return (tuple(t.shape),tuple(t.stride()),t.storage_offset(),t.dtype)
            base=grouped[0][1]
            if any(signature(t)!=signature(base) for _,t,_ in grouped):
                raise ValueError('shared storage with non-identical views: '+str([k for k,_,_ in grouped]))
            if base.numel() and torch._debug_has_internal_overlap(base)!=0:
                raise ValueError('internally overlapping or unverified shared view')
            alias.append(tuple(sorted(k for k,_,_ in grouped)))
    return tuple(sorted(alias))

def shuffle(state, master_seed, stable_seed):
    groups=exact_alias_groups(state)
    canonical={k:g[0] for g in groups for k in g}
    out={}; generated={}
    for key,t in state.items():
        if not t.is_floating_point() or not t.numel():
            out[key]=t
            continue
        owner=canonical.get(key,key)
        if owner not in generated:
            source=state[owner]
            generator=torch.Generator(device='cpu').manual_seed(stable_seed(master_seed,owner)%(2**31))
            perm=source.reshape(-1)[torch.randperm(source.numel(),generator=generator)]
            x=perm.reshape(source.shape)
            if key in canonical:
                # Restore even a nonzero storage offset and noncontiguous exact view.
                extent=source.storage_offset()+1+sum((s-1)*d for s,d in zip(source.shape,source.stride()))
                base=torch.empty(extent,dtype=source.dtype,device='cpu')
                x=base.as_strided(source.shape,source.stride(),source.storage_offset()).copy_(x)
                generated[owner]=x
            else:
                out[key]=x.clone()
                continue
        out[key]=generated[owner]
    if exact_alias_groups(out)!=groups:
        raise RuntimeError('intervention broke shared storage graph')
    return out

def require_preserved(a,b):
    g=exact_alias_groups(a)
    if g!=exact_alias_groups(b):
        raise RuntimeError('shared parameter graph changed')
    if list(a)!=list(b) or any(a[k].shape!=b[k].shape or a[k].dtype!=b[k].dtype for k in a):
        raise RuntimeError('named schema changed')
    for grp in g:
        k=grp[0]
        if a[k].stride()!=b[k].stride() or a[k].storage_offset()!=b[k].storage_offset():
            raise RuntimeError('shared view layout changed')
    return g
