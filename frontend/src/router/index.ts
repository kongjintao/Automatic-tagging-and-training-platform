import { createRouter, createWebHistory } from 'vue-router'

import AgentView from '../views/AgentView.vue'
import AnnotationWorkspace from '../views/AnnotationWorkspace.vue'
import DashboardView from '../views/DashboardView.vue'
import DatasetView from '../views/DatasetView.vue'
import InferenceView from '../views/InferenceView.vue'
import LoginView from '../views/LoginView.vue'
import ModelsView from '../views/ModelsView.vue'
import ProjectsView from '../views/ProjectsView.vue'
import TrainingCreateView from '../views/TrainingCreateView.vue'
import TrainingMonitorView from '../views/TrainingMonitorView.vue'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/login', component: LoginView, meta: { public: true } },
    { path: '/', component: DashboardView },
    { path: '/projects', component: ProjectsView },
    { path: '/datasets/:datasetId', component: DatasetView },
    { path: '/datasets/:datasetId/annotate', component: AnnotationWorkspace },
    { path: '/training/create', component: TrainingCreateView },
    { path: '/training/:jobId/monitor', component: TrainingMonitorView },
    { path: '/models', component: ModelsView },
    { path: '/inference', component: InferenceView },
    { path: '/agent', component: AgentView },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})

router.beforeEach((to) => {
  const token = localStorage.getItem('access_token')
  if (!to.meta.public && !token) {
    return { path: '/login', query: { redirect: to.fullPath } }
  }
  if (to.path === '/login' && token) {
    return '/'
  }
  return true
})
