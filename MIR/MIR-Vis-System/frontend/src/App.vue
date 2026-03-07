<template>
  <div class="app-container">
    <div class="header">
      <h1>多模态意图识别可视化分析平台</h1>
      <p class="subtitle">一个鲁棒且可解释的多模态分析系统</p>
    </div>

    <div class="main-content">
      <!-- 左侧：数据输入区 -->
      <div class="left-panel">
        <el-card class="upload-card">
          <template #header>
            <div class="card-header">
              <span><el-icon><VideoPlay /></el-icon> 数据导入</span>
            </div>
          </template>
          
          <!-- 上传组件 -->
          <el-upload
            class="upload-demo"
            drag
            action="http://localhost:5000/api/upload"
            :on-success="handleUploadSuccess"
            :show-file-list="false"
          >
            <el-icon class="el-icon--upload"><upload-filled /></el-icon>
            <div class="el-upload__text">拖拽视频到此处 或 <em>点击上传</em></div>
          </el-upload>

          <!-- 视频播放器 -->
          <div v-if="videoUrl" class="video-wrapper">
            <video :src="videoUrl" controls class="video-player"></video>
            <div class="video-info" v-if="analysisResult">
              <el-tag type="info">识别文本: {{ analysisResult.meta.text }}</el-tag>
            </div>
          </div>
        </el-card>

        <!-- 控制栏 -->
        <el-card class="control-card" v-if="uploadedFilename">
          <div class="controls">
            <el-select v-model="selectedModel" placeholder="选择模型" size="large">
              <el-option label="CDPR" value="CDPR"></el-option>
              <el-option label="CESF" value="CESF"></el-option>
              <el-option label="PRPE" value="PRPE"></el-option>
            </el-select>
            <el-button type="primary" size="large" @click="startAnalysis" :loading="analyzing">
              开始多模态分析
            </el-button>
          </div>
        </el-card>
      </div>

      <!-- 右侧：结果可视化区 -->
      <div class="right-panel">
        <el-card class="result-card">
          <template #header>
            <div class="card-header">
              <span><el-icon><DataAnalysis /></el-icon> 智能分析仪表盘</span>
            </div>
          </template>

          <div v-if="analysisResult" class="results-content">
            <!-- 1. 意图标签 -->
            <div class="intent-display">
              <div class="label-title">预测意图</div>
              <el-tag 
                :type="getIntentType(analysisResult.result.intent)" 
                effect="dark" 
                class="intent-tag"
              >
                {{ analysisResult.result.intent }}
              </el-tag>
            </div>

            <!-- 2. 置信度分布 -->
            <div class="confidence-section">
              <div class="section-title">置信度分布</div>
              <div v-for="(prob, label) in analysisResult.result.probabilities" :key="label" class="progress-item">
                <span>{{ label }}</span>
                <!-- <el-progress 
                  :percentage="prob * 100" 
                  :status="label === 'Taunt' ? 'exception' : ''"
                /> -->
                <el-progress 
                  :percentage="+(prob * 100).toFixed(1)"
                  :color="label === 'Taunt' ? '#F56C6C' : '#409EFF'"
                />
              </div>
            </div>

            <!-- 3. 思维链推理路径 (核心展示) -->
            <div class="cot-section">
              <div class="section-title">
                <el-icon><Cpu /></el-icon> 推理路径
              </div>
              <div class="cot-box">
                {{ analysisResult.result.reasoning_path }}
              </div>
            </div>
          </div>

          <div v-else class="empty-state">
            <el-empty description="请上传视频并开始分析" />
          </div>
        </el-card>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import axios from 'axios'
import { UploadFilled, VideoPlay, DataAnalysis, Cpu } from '@element-plus/icons-vue'

const videoUrl = ref('')
const uploadedFilename = ref('')
const selectedModel = ref('CESF')
const analyzing = ref(false)
const analysisResult = ref(null)

const handleUploadSuccess = (response) => {
  uploadedFilename.value = response.filename
  // 这里在真实环境中应该引用后端返回的静态资源路径
  // 演示时直接创建本地 URL
  // videoUrl.value = `http://localhost:5000/uploads/${response.filename}`
  // 为了演示方便，这里只是模拟
  // videoUrl.value = 'mock_video_url.mp4' 
  videoUrl.value = `http://localhost:5000/uploads/${response.filename}`
  analysisResult.value = null
  ElMessage.success('视频上传成功')
}

const startAnalysis = async () => {
  analyzing.value = true
  try {
    const res = await axios.post('http://localhost:5000/api/analyze', {
      filename: uploadedFilename.value,
      model: selectedModel.value
    })
    analysisResult.value = res.data
  } catch (error) {
    ElMessage.error('分析失败')
  } finally {
    analyzing.value = false
  }
}

const getIntentType = (intent) => {
  if (intent.includes('Taunt')) return 'danger'
  if (intent.includes('Praise')) return 'success'
  return 'primary'
}
</script>

<style scoped>
.app-container { max-width: 1400px; margin: 0 auto; padding: 20px; font-family: 'Helvetica Neue', Helvetica, 'PingFang SC', sans-serif; }
.header { text-align: center; margin-bottom: 30px; }
.header h1 { color: #303133; margin-bottom: 10px; }
.subtitle { color: #909399; font-size: 14px; }

.main-content { display: flex; gap: 25px; }
.left-panel { flex: 4; display: flex; flex-direction: column; gap: 20px; }
.right-panel { flex: 6; }

.video-player { width: 100%; border-radius: 8px; margin-top: 15px; background: #1a1a1a; border: 1px solid #e4e7ed; max-height: 400px; object-fit: contain; }
.video-info { margin-top: 10px; }
.controls { display: flex; gap: 15px; align-items: center; justify-content: space-between; }

.intent-display { text-align: center; margin-bottom: 25px; padding: 20px; background: #f5f7fa; border-radius: 8px; }
.label-title { color: #606266; margin-bottom: 10px; font-size: 16px; }
.intent-tag { font-size: 24px; padding: 20px 40px; height: auto; }

.section-title { font-weight: bold; margin-bottom: 15px; display: flex; align-items: center; gap: 5px; color: #303133; border-left: 4px solid #409EFF; padding-left: 10px; }

.cot-box { 
  background: #ecf5ff; 
  padding: 15px; 
  border-radius: 6px; 
  line-height: 1.8; 
  color: #409EFF; 
  font-family: monospace; 
  white-space: pre-wrap; 
  border: 1px solid #d9ecff;
}

.progress-item { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
.progress-item span { width: 80px; font-size: 14px; }
.progress-item .el-progress { flex: 1; }
</style>