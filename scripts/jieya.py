import zipfile
 
f = zipfile.ZipFile('/openbayes/input/input1/dataset.zip','r')
for file in f.namelist():
    f.extract(file,'/openbayes/input/input1')
print('finish')
f.close()