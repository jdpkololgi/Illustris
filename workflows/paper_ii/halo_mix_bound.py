"""Analytic extremum for two constant probabilities at the observed mean rate."""
import csv
import gzip
from pathlib import Path
from statistics import fmean, pstdev
from math import sqrt

def bound(y, s):
    # y = c + (p_sat-c)*s; c >= 0 and p_sat <= 1
    gap = min(y/s, (1-y)/(1-s))
    return y-gap*s, y+gap*(1-s), gap

def main():
    p = Path('/pscratch/sd/d/dkololgi/paper2_halos_20261231/review')
    data = {}
    with gzip.open(p/'common_jk.csv.gz','rt') as stream:
        for r in csv.DictReader(stream):
            if r['sample']!='strict' or r['mode']!='local' or float(r['bin'])!=0: continue
            if r['pop'] not in ('loa','all'): continue
            k = 'Y' if r['pop']=='loa' else 'sat'
            data[k,int(r['j']),int(r['level'])] = float(r[k])
    def result(a,b):
        y = [data['Y',a,i] for i in range(3)]
        s = [data['sat',b,i] for i in range(3)]
        c,t,g = bound(fmean(y), fmean(s))
        pred = g*(s[2]-s[0])
        return [fmean(y), fmean(s), c, t, g, pred, y[2]-y[0], y[2]-y[0]-pred]
    for name,x,l,m in zip('rate sat central_maxgap satellite_maxgap maxgap predicted observed residual'.split(),
                          result(0,0),zip(*(result(j,0) for j in range(1,49))),
                          zip(*(result(0,j) for j in range(1,49)))):
        print(name, x, sqrt(47*(pstdev(l)**2+pstdev(m)**2)))

if __name__=='__main__':
    main()
