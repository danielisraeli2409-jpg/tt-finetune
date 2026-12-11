"""Original 12721 candidate body, extracted from its historical CLI."""

import copy


def candidate(old):
 p=copy.deepcopy(old);points=p['experimental_compile_load_lifetimes']['owner_policy']['points'];actual=p['owner_completion_retirement']['points'];have={(x['block'],x['before_event'])for x in actual};added=[]
 active={'first'}|{x['block']for x in p['variant_schedule']['startup']+p['variant_schedule']['cycle']}
 for point in points:
  key=(point['block'],point['before_event'])
  if point['block']in active and key not in have:actual.append(copy.deepcopy(point));have.add(key);added.append(copy.deepcopy(point))
 assert added;actual.sort(key=lambda x:(x['block'],x['before_event']));p['experimental_final_domain_metadata_preparation']=bool(p['experimental_private_L1_workspace'].get('private_L1_source_operations',[]))
 # The source resource report is the authority for positive L1; callers can set
 # this preparation policy after checking that report without checkpoint names.
 return p,added
