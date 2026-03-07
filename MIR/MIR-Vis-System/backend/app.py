import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from model_engine import InferenceEngine
from preprocessor import DataPreprocessor

app = Flask(__name__)
CORS(app)  # 允许前端跨域调用

# 配置上传路径
UPLOAD_FOLDER = './uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 初始化核心模块
engine = InferenceEngine()
preprocessor = DataPreprocessor()

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """
    文件上传接口
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file:
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)
        
        # 返回文件的访问路径或ID
        return jsonify({
            "message": "Upload successful", 
            "filename": filename,
            "path": save_path
        })

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """
    提供上传文件的静态访问路由
    """
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/api/analyze', methods=['POST'])
def analyze_video():
    """
    核心分析接口
    """
    data = request.json
    filename = data.get('filename')
    model_name = data.get('model', 'CESF')
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    if not os.path.exists(video_path):
        return jsonify({"error": "File not found"}), 404

    try:
        # 1. 数据预处理 (模拟模态解耦过程)
        # 提取音频、视频帧、ASR转写文本
        multimodal_input = preprocessor.process(video_path)
        
        # 2. 模型推理
        # 调用选定的模型进行预测
        result = engine.predict(model_name, multimodal_input)
        
        response = {
            "status": "success",
            "meta": multimodal_input['meta'], # 返回ASR文本等元数据
            "result": result
        }
        return jsonify(response)

    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)