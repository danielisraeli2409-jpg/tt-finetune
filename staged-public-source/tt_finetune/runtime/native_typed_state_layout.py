"""Validate serialized plural state metadata without allocating model tensors."""
from copy import deepcopy
import hashlib
import json

import torch


def _positive(value):return type(value)is int and value>0
def _sha(value):return isinstance(value,str)and len(value)==64 and all(c in'0123456789abcdef'for c in value)


class SerializedMixedLaneTerminalLayout:
    """Metadata-only peer of MixedLaneTerminalLayout for isolated workers.

    Construction validates structure/hashes only and creates no tensor,
    zero/weight initializers, source model, optimizer or hardware owner.
    """
    def __init__(self,document):
        if not isinstance(document,dict):raise ValueError('Serialized typed layout needs its source document')
        value=deepcopy(document);expected=value.pop('sha256',None)
        if not _sha(expected)or hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()!=expected:
            raise ValueError('Serialized typed layout source seal changed')
        if (set(value)!={'schema','source_identity','source_global_parameter_order','lanes',
                        'one_homogeneous_terminal_ABI_compatible','Native_writer_reader_resume_qualified'}
                or value['schema']!='plural_typed_optimizer_arenas_v1'or not _sha(value['source_identity'])
                or value['one_homogeneous_terminal_ABI_compatible']is not False
                or type(value['Native_writer_reader_resume_qualified'])is not bool):
            raise ValueError('Serialized typed layout schema/source/precision contract differs')
        order=value['source_global_parameter_order'];lanes=value['lanes']
        if (not isinstance(order,list)or not order or any(not isinstance(n,str)or not n for n in order)
                or len(order)!=len(set(order))or not isinstance(lanes,list)or len(lanes)<2):
            raise ValueError('Serialized typed layout needs every unique original source parameter')
        names=[];dtypes=[]
        for index,lane in enumerate(lanes):
            if (not isinstance(lane,dict)or set(lane)!={'lane','tensor_key','dtype','shape','plane_order','parameter_names','regions','gradient_layout_sha256'}
                    or lane['lane']!=index or type(lane['lane'])is not int
                    or lane['tensor_key']!=f'optimizer_state.lane_{index}'
                    or lane['dtype']not in('torch.bfloat16','torch.float32')
                    or not _sha(lane['gradient_layout_sha256'])
                    or lane['plane_order']!=['parameter','first_moment','second_moment']):
                raise ValueError('Serialized typed lane identity, precision or plane order differs')
            shape=lane['shape'];local=lane['parameter_names'];regions=lane['regions']
            if (not isinstance(shape,list)or len(shape)!=2 or not _positive(shape[0])or shape[0]%768
                    or shape[1]!=32 or not isinstance(local,list)or not local
                    or any(name not in order for name in local)or len(local)!=len(set(local))
                    or not isinstance(regions,list)or not regions):
                raise ValueError('Serialized typed lane physical geometry or parameter roster differs')
            cursor=0;found=[]
            for region in regions:
                if (not isinstance(region,dict)or not {'layer','short_name','parameter_name','logical_shape','physical_shape','page_offset','page_count'}<=set(region)
                        or set(region)-{'layer','short_name','parameter_name','logical_shape','physical_shape','page_offset','page_count','parameter_shape','semantic_role'}
                        or region['page_offset']!=cursor or type(region['page_offset'])is not int
                        or not _positive(region['page_count'])or not isinstance(region['short_name'],str)
                        or not region['short_name']or type(region['layer'])is not int):
                    raise ValueError('Serialized typed regions omit or alias physical pages')
                logical=region['logical_shape'];physical=region['physical_shape']
                if (not isinstance(logical,list)or not isinstance(physical,list)or len(logical)!=2 or len(physical)!=2
                        or any(not _positive(n)for n in(*logical,*physical))
                        or any(n%32 for n in physical)or any(a>b for a,b in zip(logical,physical,strict=True))
                        or physical[0]*physical[1]//1024!=region['page_count']):
                    raise ValueError('Serialized typed region changes physical tile geometry')
                name=region['parameter_name']
                if name is not None:
                    if name not in local or name in found:raise ValueError('Serialized typed regions duplicate/omit source parameters')
                    found.append(name)
                    if 'parameter_shape'in region:
                        role=region.get('semantic_role');parameter_shape=region['parameter_shape']
                        if role=='ia3_scale':
                            if (lane['dtype']!='torch.float32'or parameter_shape!=logical or min(logical)!=1):
                                raise ValueError('Serialized typed IA3 scale changes its source FP32 matrix shape')
                        elif role!='module_parameter'or parameter_shape!=[logical[1]]or logical[0]!=1:
                            raise ValueError('Serialized typed vector changes its actual source shape/role')
                elif 'parameter_shape'in region or logical!=physical:
                    raise ValueError('Serialized typed alignment padding cannot hide logical parameters')
                cursor+=region['page_count']
            if cursor*32!=shape[0]//3 or set(found)!=set(local):
                raise ValueError('Serialized typed regions do not cover the entire physical arena')
            names.extend(local);dtypes.append(lane['dtype'])
        if len(names)!=len(set(names))or set(names)!=set(order)or len(dtypes)!=len(set(dtypes)):
            raise ValueError('Serialized precision lanes duplicate roots or invent a mixed-dtype arena')
        value['sha256']=expected;self._document=value
        self.source_identity=value['source_identity']

    def document(self):return deepcopy(self._document)

    def _validate(self,states):
        lanes=self._document['lanes']
        if not isinstance(states,tuple)or len(states)!=len(lanes):raise ValueError('Serialized typed state requires every physical lane')
        devices=set()
        for lane,value in zip(lanes,states,strict=True):
            if (not isinstance(value,torch.Tensor)or str(value.dtype)!=lane['dtype']or list(value.shape)!=lane['shape']):
                raise ValueError('Serialized typed state changes original precision or physical arena shape')
            devices.add(value.device)
        if len(devices)!=1:raise ValueError('Serialized typed state lanes do not share an execution device')

    def tensor_payload(self,states):
        self._validate(states)
        return {lane['tensor_key']:value for lane,value in zip(self._document['lanes'],states,strict=True)}

    def restore_payload(self,payload,*,saved_manifest):
        if saved_manifest!=self._document:raise ValueError('Serialized typed resume source/layout identity changed')
        keys=[lane['tensor_key']for lane in self._document['lanes']]
        if not isinstance(payload,dict)or set(payload)!=set(keys):raise ValueError('Serialized typed payload omits/adds a physical lane')
        states=tuple(payload[key]for key in keys);self._validate(states);return states

    def logical_planes(self,states):
        """Existing packed TILE32 page permutation; no floating arithmetic."""
        self._validate(states);planes=[]
        for index in range(3):
            result={}
            for lane,state in zip(self._document['lanes'],states,strict=True):
                rows=state.shape[0]//3;pages=state[index*rows:(index+1)*rows]
                for region in lane['regions']:
                    name=region['parameter_name']
                    if name is None:continue
                    height,width=region['physical_shape'];logical_height,logical_width=region['logical_shape']
                    start=region['page_offset']*32;stop=start+region['page_count']*32
                    matrix=pages[start:stop].reshape(height//32,width//32,32,32).permute(0,2,1,3).reshape(height,width)
                    value=matrix[:logical_height,:logical_width]
                    if 'parameter_shape'in region:value=value.reshape(region['parameter_shape'])
                    result[name]=value.contiguous().clone()
            planes.append({name:result[name]for name in self._document['source_global_parameter_order']})
        return tuple(planes)
