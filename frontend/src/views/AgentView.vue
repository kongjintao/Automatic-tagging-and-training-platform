<template>
  <AppShell>
    <h1 class="page-title">AI Agent</h1>

    <section class="card">
      <div class="grid grid-3">
        <el-form-item label="关联数据集">
          <el-select v-model="selectedDatasetId" :loading="contextLoading" clearable filterable placeholder="可选">
            <el-option v-for="dataset in datasets" :key="dataset.id" :label="dataset.name" :value="dataset.id" />
          </el-select>
        </el-form-item>
        <el-form-item label="关联训练任务">
          <el-select v-model="selectedTrainingJobId" :loading="contextLoading" clearable filterable placeholder="可选">
            <el-option
              v-for="job in trainingJobs"
              :key="job.id"
              :label="`#${job.id} ${job.model_name} ${job.status}`"
              :value="job.id"
            />
          </el-select>
        </el-form-item>
        <el-form-item label="关联模型版本">
          <el-select v-model="selectedModelId" :loading="contextLoading" clearable filterable placeholder="可选">
            <el-option
              v-for="model in models"
              :key="model.id"
              :label="`#${model.id} ${model.name}`"
              :value="model.id"
            />
          </el-select>
        </el-form-item>
      </div>
      <el-alert :title="contextHint" type="info" show-icon :closable="false" style="margin-bottom: 12px" />

      <div ref="chatPanel" class="chat-panel">
        <div v-if="!messages.length" class="empty-chat">
          Agent 只能做只读分析，不能执行平台操作。你可以先选择数据集、训练任务或模型版本，再提问。
        </div>
        <div v-for="(item, index) in messages" :key="index" :class="['chat-message', item.role]">
          <div class="message-role">{{ item.role === 'user' ? '你' : 'Agent' }}</div>
          <div class="message-content">{{ item.content }}</div>
        </div>
      </div>

      <el-input
        v-model="message"
        type="textarea"
        :rows="4"
        placeholder="询问数据集质量、训练日志、参数建议，或继续追问上一轮回答"
        @keydown.ctrl.enter.prevent="ask"
      />
      <div class="toolbar" style="margin-top: 12px">
        <el-button type="primary" :loading="loading" :disabled="!message.trim()" @click="ask">发送</el-button>
        <el-button :loading="contextLoading" @click="loadContextOptions">刷新上下文</el-button>
        <el-button :disabled="!messages.length" @click="clearConversation">清空会话</el-button>
      </div>
    </section>
  </AppShell>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'
import { useRoute } from 'vue-router'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'
import { visibleDatasets } from '../utils/datasets'

type DatasetRow = {
  id: number
  name: string
  task_type: string
}

type TrainingJobRow = {
  id: number
  model_name: string
  status: string
}

type ModelRow = {
  id: number
  name: string
  model_name: string
}

type ChatMessage = {
  role: 'user' | 'assistant'
  content: string
}

const SESSION_KEY = 'visiontrain.agent.messages'
const HISTORY_LIMIT = 16

const route = useRoute()
const message = ref('')
const messages = ref<ChatMessage[]>([])
const loading = ref(false)
const contextLoading = ref(false)
const datasets = ref<DatasetRow[]>([])
const trainingJobs = ref<TrainingJobRow[]>([])
const models = ref<ModelRow[]>([])
const selectedDatasetId = ref<number>()
const selectedTrainingJobId = ref<number>()
const selectedModelId = ref<number>()
const chatPanel = ref<HTMLElement | null>(null)

const contextHint = computed(() => {
  const selected = []
  if (selectedDatasetId.value) selected.push(`数据集 #${selectedDatasetId.value}`)
  if (selectedTrainingJobId.value) selected.push(`训练任务 #${selectedTrainingJobId.value}`)
  if (selectedModelId.value) selected.push(`模型 #${selectedModelId.value}`)
  return selected.length
    ? `本次提问将读取：${selected.join('、')}。Agent 仍然只能做只读分析。`
    : '未选择关联对象时，Agent 只能根据当前页面、会话历史和通用规则回答。'
})

function optionalNumber(value: number | undefined) {
  return value || undefined
}

function getErrorMessage(error: unknown) {
  const responseError = error as { response?: { data?: { detail?: string } }; message?: string }
  return responseError.response?.data?.detail || responseError.message || '请求失败'
}

function loadStoredMessages() {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY)
    if (!raw) return
    const parsed = JSON.parse(raw) as ChatMessage[]
    if (!Array.isArray(parsed)) {
      sessionStorage.removeItem(SESSION_KEY)
      return
    }
    messages.value = parsed
      .filter((item) => ['user', 'assistant'].includes(item.role) && String(item.content || '').trim())
      .slice(-HISTORY_LIMIT)
  } catch {
    sessionStorage.removeItem(SESSION_KEY)
  }
}

function persistMessages() {
  sessionStorage.setItem(SESSION_KEY, JSON.stringify(messages.value.slice(-HISTORY_LIMIT)))
}

function recentHistory() {
  return messages.value.slice(-HISTORY_LIMIT).map((item) => ({
    role: item.role,
    content: item.content.slice(0, 2000),
  }))
}

async function scrollToBottom() {
  await nextTick()
  if (chatPanel.value) {
    chatPanel.value.scrollTop = chatPanel.value.scrollHeight
  }
}

async function loadContextOptions() {
  contextLoading.value = true
  try {
    const [datasetsResult, jobsResult, modelsResult] = await Promise.allSettled([
      http.get<DatasetRow[]>('/datasets'),
      http.get<TrainingJobRow[]>('/training/jobs'),
      http.get<ModelRow[]>('/models'),
    ])
    const failures: string[] = []
    if (datasetsResult.status === 'fulfilled') {
      datasets.value = visibleDatasets(datasetsResult.value.data)
      if (!selectedDatasetId.value && datasets.value.length) {
        selectedDatasetId.value = datasets.value[0].id
      }
      if (selectedDatasetId.value && !datasets.value.some((dataset) => dataset.id === selectedDatasetId.value)) {
        selectedDatasetId.value = datasets.value[0]?.id
      }
    } else {
      failures.push(`数据集：${getErrorMessage(datasetsResult.reason)}`)
    }
    if (jobsResult.status === 'fulfilled') {
      trainingJobs.value = jobsResult.value.data
      if (!selectedTrainingJobId.value && trainingJobs.value.length) {
        selectedTrainingJobId.value = trainingJobs.value[0].id
      }
    } else {
      failures.push(`训练任务：${getErrorMessage(jobsResult.reason)}`)
    }
    if (modelsResult.status === 'fulfilled') {
      models.value = modelsResult.value.data
      if (!selectedModelId.value && models.value.length) {
        selectedModelId.value = models.value[0].id
      }
    } else {
      failures.push(`模型版本：${getErrorMessage(modelsResult.reason)}`)
    }
    if (failures.length) {
      ElMessage.error(`加载上下文选项失败：${failures.join('；')}`)
    }
  } finally {
    contextLoading.value = false
  }
}

async function ask() {
  const currentMessage = message.value.trim()
  if (!currentMessage || loading.value) return
  const history = recentHistory()
  messages.value.push({ role: 'user', content: currentMessage })
  message.value = ''
  await scrollToBottom()
  loading.value = true
  try {
    const { data } = await http.post('/agent/chat', {
      message: currentMessage,
      history,
      dataset_id: optionalNumber(selectedDatasetId.value),
      training_job_id: optionalNumber(selectedTrainingJobId.value),
      model_id: optionalNumber(selectedModelId.value),
      context: {
        current_page: 'agent',
        route_path: route.path,
        route_full_path: route.fullPath,
        dataset_id: optionalNumber(selectedDatasetId.value),
        training_job_id: optionalNumber(selectedTrainingJobId.value),
        model_id: optionalNumber(selectedModelId.value),
      },
    })
    messages.value.push({ role: 'assistant', content: data.answer })
  } catch (error) {
    const errorText = `Agent 请求失败：${getErrorMessage(error)}`
    ElMessage.error(errorText)
    messages.value.push({ role: 'assistant', content: errorText })
  } finally {
    loading.value = false
    await scrollToBottom()
  }
}

function clearConversation() {
  messages.value = []
  sessionStorage.removeItem(SESSION_KEY)
}

watch(messages, persistMessages, { deep: true })

onMounted(async () => {
  selectedDatasetId.value = Number(route.query.dataset_id || 0) || undefined
  selectedTrainingJobId.value = Number(route.query.training_job_id || 0) || undefined
  selectedModelId.value = Number(route.query.model_id || 0) || undefined
  loadStoredMessages()
  await loadContextOptions()
  await scrollToBottom()
})
</script>

<style scoped>
.chat-panel {
  min-height: 220px;
  max-height: 440px;
  margin-bottom: 14px;
  padding: 14px;
  overflow: auto;
  border: 1px solid #b9dcf5;
  border-radius: 8px;
  background: linear-gradient(135deg, #f7fbff, #e8f5ff);
}

.empty-chat {
  color: #5d7792;
}

.chat-message {
  display: flex;
  gap: 12px;
  margin-bottom: 14px;
}

.message-role {
  flex: 0 0 64px;
  color: #2471bd;
  font-weight: 700;
}

.message-content {
  flex: 1;
  white-space: pre-wrap;
  line-height: 1.65;
}

.chat-message.user .message-content {
  color: #064b97;
}

.chat-message.assistant .message-content {
  color: #12344d;
}
</style>
