import csv
import json

def tsv_to_json(tsv_file, json_file, dataset,label_maps):
    json_data = []
    
    with open(tsv_file, 'r', encoding='utf-8') as file:
        reader = csv.reader(file, delimiter='\t')
        for idx, row in enumerate(reader):
            if idx == 0:
                continue

            json_obj = {
                "id": idx,
                "video": f"{dataset}_{row[0]}.mp4",
                "conversations": [
                    {
                        "from": "human",
                        "value": f"The video is:<video> The text of the main speaker's speech is:{row[1]} There are twelve intent labels: ['Acknowledge', 'Agreement', 'Answer', 'Apology', 'Backchannel', 'Command', 'Disagreement', 'Greeting', 'Statement Opinion', 'Others', 'Question', 'Statement Non Opinion']. Please select a label that best reflects the speaker's intention from the above twelve intent labels based on the text, video and audio. Only answer the intent label."
                    },
                    {
                        "from": "gpt",
                        "value": f"{label_maps[row[2]]}"
                    }
                ],
                "videos": [
                    f"/home/sharing/disk1/Datasets/IEMOCAP-DA/raw_data_w_audio/{row[0]}.mp4"
                ]
            }
            
            json_data.append(json_obj)

    with open(json_file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, indent=4)

if __name__ == '__main__':
    dataset = 'iemocap_da'
    label_maps = {
            'a': 'Acknowledge', 'ag': 'Agreement', 'ans': 'Answer', 'ap': 'Apology', 
            'b': 'Backchannel', 'c': 'Command', 'dag': 'Disagreement', 'g': 'Greeting',
            'o': 'Statement Opinion', 'oth': 'Others', 'q': 'Question', 's': 'Statement Non Opinion'
            }
    tsv_file = f'/home/sharing/disk1/Datasets/IEMOCAP-DA/test.tsv'
    json_file = f'/home/wangyifan/CC/AAAI2026/Baselines/LLaMA-Factory/alter/iemocap_da_test.json'
    tsv_to_json(tsv_file, json_file, dataset,label_maps)
