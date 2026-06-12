<script setup>
import { ref } from 'vue'
import { detectSingle } from '../api'
import StatusBadge from './StatusBadge.vue'

const props = defineProps({ config: { type: Object, required: true } })

const file = ref(null)
const previewUrl = ref('')
const threshold = ref(props.config.defaultThreshold)
const strict = ref(false)
const loading = ref(false)
const error = ref('')
const result = ref(null)
const dragover = ref(false)
const fileInput = ref(null)

function pickFile(f) {
  if (!f || !f.type.startsWith('image/')) return
  file.value = f
  previewUrl.value = URL.createObjectURL(f)
  result.value = null
  error.value = ''
}

function onDrop(e) {
  dragover.value = false
  pickFile(e.dataTransfer.files[0])
}

async function run() {
  if (!file.value) {
    error.value = '请先选择一张照片'
    return
  }
  loading.value = true
  error.value = ''
  try {
    result.value = await detectSingle(file.value, threshold.value, strict.value)
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

function fmt(v) {
  return v === null || v === undefined ? '-' : v.toFixed(3)
}
</script>

<template>
  <div class="split">
    <div class="card">
      <h3>上传照片</h3>
      <div
        class="dropzone"
        :class="{ dragover }"
        @click="fileInput.click()"
        @dragover.prevent="dragover = true"
        @dragleave="dragover = false"
        @drop.prevent="onDrop"
      >
        <img v-if="previewUrl && !result" :src="previewUrl" class="preview" alt="预览" />
        <template v-else-if="!previewUrl">点击选择 或 拖拽照片到这里</template>
        <template v-else>已选择：{{ file.name }}</template>
      </div>
      <input ref="fileInput" type="file" accept="image/*" hidden @change="pickFile($event.target.files[0])" />

      <div class="form-row" style="margin-top: 14px">
        <label class="title">EAR 闭眼阈值：{{ threshold.toFixed(2) }}</label>
        <input v-model.number="threshold" type="range" min="0.10" max="0.30" step="0.01" />
        <div class="hint">越大越容易判闭眼；漏报调大，误报多调小</div>
      </div>
      <div class="form-row">
        <label class="check-label">
          <input v-model="strict" type="checkbox" />
          严格模式（侧脸/模糊/过小等"不确定"也算疑似）
        </label>
      </div>
      <button class="btn" :disabled="loading" @click="run">
        {{ loading ? '检测中…' : '开始检测' }}
      </button>
      <div v-if="error" class="error-box">{{ error }}</div>
    </div>

    <div class="card">
      <h3>检测结果</h3>
      <template v-if="result">
        <p>
          <StatusBadge :status="result.status" />
          　共 <b>{{ result.nFaces }}</b> 张人脸，闭眼 <b>{{ result.nClosed }}</b>，不确定
          <b>{{ result.nUncertain }}</b>
        </p>
        <img :src="result.annotated" style="max-width: 100%; border-radius: 8px" alt="标注结果" />
        <table v-if="result.faces.length" class="result-table" style="margin-top: 12px">
          <thead>
            <tr><th>#</th><th>状态</th><th>左眼 EAR</th><th>右眼 EAR</th><th>说明</th></tr>
          </thead>
          <tbody>
            <tr v-for="f in result.faces" :key="f.index">
              <td>{{ f.index }}</td>
              <td>{{ f.state }}{{ f.definite ? '（确定）' : '' }}</td>
              <td>{{ fmt(f.leftEye.ear) }}</td>
              <td>{{ fmt(f.rightEye.ear) }}</td>
              <td class="detail">{{ f.reason }}</td>
            </tr>
          </tbody>
        </table>
      </template>
      <p v-else style="color: var(--muted)">上传照片并点击"开始检测"后，这里显示标注结果。</p>
    </div>
  </div>
</template>
