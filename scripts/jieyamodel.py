import zipfile
 
f = zipfile.ZipFile('/openbayes/input/input0/saratrx_mmdet3.0.zip','r')
for file in f.namelist():
    f.extract(file,'/openbayes/input/input0')
print('finish')
f.close()