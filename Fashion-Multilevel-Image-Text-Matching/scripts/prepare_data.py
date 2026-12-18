"""Build FashionGen metadata with the original row and product-ID ordering."""
import argparse
from pathlib import Path
import json
import h5py
import numpy as np


def to_python(value):
    if isinstance(value, (bytes,np.bytes_)):
        return value.decode('iso-8859-1')
    return value.item() if isinstance(value,np.generic) else value


def prepare(root, split):
    root=Path(root)
    outputs=[root/'info_data.json',root/'productid_list.json']
    if any(p.exists() for p in outputs):
        raise FileExistsError('Metadata exists; use a new prepared-data directory')
    with h5py.File(root/f'fashiongen_256_256_{split}.h5','r') as data:
        keys=[key for key in data if key not in ('index_2','input_image')]
        records=[];products=[]
        for i in range(len(data['index_2'])):
            record={key:to_python(data[key][i][0]) for key in keys}
            record['index_2']=to_python(data['index_2'][i])
            records.append(record)
            pid=int(data['input_productID'][i][0])
            if not products or products[-1][0] != pid:
                products.append([pid,[i]])
            else:
                products[-1][1].append(i)
    for path,values in zip(outputs,[records,products]):
        path.write_text(json.dumps(values,ensure_ascii=False,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--split',choices=['train','validation'],required=True)
    args=parser.parse_args()
    prepare(args.data_root,args.split)
