"""Actual data-owner epoch boundaries; invocation cutoffs are not epochs."""
CONTRACT='ACTUAL_PREPARED_CURSOR_EPOCH_BOUNDARIES_V1'

def observed_epoch_end(cursor):
    original=getattr(cursor,'actual_epoch_end',None)
    value=original()if callable(original)else cursor.at_epoch_end()
    if type(value)is not bool:raise ValueError('Epoch boundary requires actual cursor exhaustion proof')
    return value

def document(values):
    values=list(values)
    if not values or any(type(value)is not bool for value in values):
        raise ValueError('Epoch boundaries require one actual Boolean per optimizer update')
    return dict(contract=CONTRACT,complete=values)

def require(document_value,*,steps):
    if (not isinstance(document_value,dict)or set(document_value)!={'contract','complete'}
            or document_value['contract']!=CONTRACT or not isinstance(document_value['complete'],list)
            or len(document_value['complete'])!=steps
            or any(type(value)is not bool for value in document_value['complete'])):
        raise ValueError('Epoch evaluation requires actual prepared cursor epoch-boundary metadata')
    return tuple(document_value['complete'])
