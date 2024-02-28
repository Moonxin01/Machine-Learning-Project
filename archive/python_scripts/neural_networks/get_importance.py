importance_dir = "/home/dirk/Documents/GitHub/data/Data_1996_2016/importance/"
import pandas as pd
import os

def get_files_in_directory(directory):
    files = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            files.append(file)
    return files
def get_top_features_from_csv(filename, n=20):
    # Read the CSV file into a DataFrame
    df = pd.read_csv(filename)

    # Sort the DataFrame by importance values in descending order and select top n features
    top_features = df.nlargest(n, 'Importance')

    return top_features


def main():
    list_of_csv = get_files_in_directory(directory=importance_dir)
    for csv in list_of_csv:
        print(csv)
        print(get_top_features_from_csv(filename=importance_dir+csv))

if __name__ == '__main__':
    main()
