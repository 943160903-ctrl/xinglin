import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import 'element-plus/dist/index.css'
import './style.css'
import App from './App.vue'
import KnowledgeGraphView from './components/KnowledgeGraphView.vue'

// 用路径区分两个页面，避免为了一个图谱页引入完整 router。
const isGraphPage = window.location.pathname.replace(/\/+$/, '') === '/knowledge-graph'
const Root = isGraphPage ? KnowledgeGraphView : App

const app = createApp(Root)
app.use(ElementPlus, { locale: zhCn })
app.mount('#app')
