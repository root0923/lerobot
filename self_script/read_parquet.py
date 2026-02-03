import pandas as pd
 
# 读取 Parquet 文件
file_path = '/home/ysy/.cache/huggingface/lerobot/Jezetek/EB_fix10/meta/tasks.parquet'
df = pd.read_parquet(file_path)
 
# 查看数据基本信息
print('数据基本信息：')
df.info()
 
# 查看数据集行数和列数
rows, columns = df.shape
 
if rows < 100:
    # 短表数据（行数少于100）查看全量数据信息
    print('数据全部内容信息：')
    print(df.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('数据前几行内容信息：')
    print(df.head().to_csv(sep='\t', na_rep='nan'))