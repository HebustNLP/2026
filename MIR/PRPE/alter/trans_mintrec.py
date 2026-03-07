import csv
import json

def tsv_to_json(tsv_file, json_file, dataset):
    json_data = []
    
    with open(tsv_file, 'r', encoding='utf-8') as file:
        reader = csv.reader(file, delimiter='\t')
        for idx, row in enumerate(reader):
            if idx == 0:
                continue

            json_obj = {
                "id": idx,
                "video": f"{dataset}_{row[0]}_{row[1]}_{row[2]}.mp4",
                "conversations": [
                    {
                        "from": "human",
                        "value": f"The video is:<video> The text of the main speaker's speech is:{row[3]} There are twenty intent labels: ['Complain', 'Praise', 'Apologise', 'Thank', 'Criticize', 'Agree', 'Taunt', 'Flaunt', 'Joke', 'Oppose', 'Comfort', 'Care', 'Inform', 'Advise', 'Arrange', 'Introduce', 'Leave', 'Prevent', 'Greet', 'Ask for help']. Please select a label that best reflects the speaker's intention from the above twenty intent labels based on the text, video and audio. Only answer a intent label."
                    },
                    {
                        "from": "gpt",
                        "value": f"{row[4]}"
                    }
                ],
                "videos": [
                    f"/home/sharing/disk1/Datasets/MMSU/MIntRec/video/MIntRec_{row[0]}_{row[1]}_{row[2]}.mp4"
                ]
            }
            
            json_data.append(json_obj)

    with open(json_file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, indent=4)

if __name__ == '__main__':
    dataset = 'mintrec'
    tsv_file = f'/home/sharing/disk1/Datasets/MIntRec/in-scope/test.tsv'
    json_file = f'/home/wangyifan/Multimodal_Understand/LLaMA-Factory/alter/mintrec_test.json'
    tsv_to_json(tsv_file, json_file, dataset)
