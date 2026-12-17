import colocation_proc as coloc
import pandas as pd

filename = "/home/behrensg/demo_jupyter/colocat_database/combined_database_April_December_2025_entire.csv"
df = pd.read_csv(filename)

#coloc.print_colocations_for_cloud_signal(df,scream=True)

time = "2025-07-25 17:13:00"  # 20
print(coloc.AWS_time_select(time).source_file)

ea_data = coloc.earthcare_load(time, 1.0, 'Arctic', product_type='/L2b/ACM_CAP_2B/')

#print(ea_data)
