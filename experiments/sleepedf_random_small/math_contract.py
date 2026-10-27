def micro_weight(n_valid,total_valid):
 if not 0<n_valid<=total_valid:raise ValueError('No valid-label denominator')
 return n_valid/total_valid
