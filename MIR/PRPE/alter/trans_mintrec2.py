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
                "video": f"{dataset}_dia{row[0]}_utt{row[1]}.mp4",
                "conversations": [
                    {
                        "from": "human",
                        "value": f"The video is:<video> The text of the main speaker's speech is:{row[2]} There are thirty intent labels: ['Acknowledge', 'Advise', 'Agree', 'Apologise', 'Arrange', 'Ask for help', 'Asking for opinions', 'Care', 'Comfort','Complain', 'Confirm', 'Criticize', 'Doubt', 'Emphasize', 'Explain', 'Flaunt','Greet','Inform', 'Introduce', 'Invite', 'Joke', 'Leave', 'Oppose', 'Plan', 'Praise', 'Prevent', 'Refuse', 'Taunt', 'Thank', 'Warn']. Please select a label that best reflects the speaker's intention from the above thirty intent labels based on the text, video and audio. Only answer the intent label."
                    },
                    {
                        "from": "gpt",
                        "value": f"{row[3]}"
                    }
                ],
                "videos": [
                    f"/home/sharing/disk1/Datasets/MIntRec2.0/in-scope/raw_data/dia{row[0]}_utt{row[1]}.mp4"
                ]
            }
            
            json_data.append(json_obj)

    with open(json_file, 'w', encoding='utf-8') as outfile:
        json.dump(json_data, outfile, indent=4)

if __name__ == '__main__':
    dataset = 'mintrec2'
    tsv_file = f'/home/sharing/disk1/Datasets/MIntRec2.0/in-scope/test.tsv'
    json_file = f'/home/wangyifan/Multimodal_Understand/LLaMA-Factory/data/mintrec2/mintrec2_test.json'
    tsv_to_json(tsv_file, json_file, dataset)
