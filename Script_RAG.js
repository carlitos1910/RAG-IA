#!/usr/bin/env python3
"""
Script para inicializar el sistema RAG con datos iniciales
"""

import asyncio
import json
from datetime import datetime

async def initialize_system():
    from main import rag_system
    
    print("🔄 Inicializando sistema RAG para Quintero...")
    
    # Datos iniciales estructurados
    initial_data = [
        # Datos demográficos
        ("Población total de Quintero: 274 habitantes distribuidos en diferentes grupos etarios", "demografia"),
        ("Grupo más vulnerable: 75 adultos mayores de 71+ años, muchos viven solos", "vulnerabilidad"),
        ("10 lactantes, 46 niños 1-18 años, 35 jóvenes 19-30, 48 adultos 31-50, 60 adultos 51-70", "demografia_detallada"),
        
        # Caso específico Pablo y Ana
        ("Caso Pablo (85) y Ana María (77): Viven en Carretera Central km 4.5, Altos de Quintero", "caso_especifico"),
        ("Ingresos: Pablo $3200, Ana $3500 = $6700 mensuales total", "finanzas"),
        ("Condiciones de salud: Pablo diabético sin tratamiento, Ana postrada desde 2015", "salud"),
        ("Situación familiar: Sin hijos, sin familiares cercanos, totalmente solos", "situacion_familiar"),
        
        # Problemas identificados
        ("Vivienda en mal estado: inundaciones, filtraciones, daños materiales", "problemas_vivienda"),
        ("Falta de medicamentos en hospitales y ausencia del médico de familia", "problemas_salud"),
        ("Precios elevados de alimentos y productos básicos por revendedores", "problemas_economicos"),
        ("Imposibilidad de reparar vivienda: bolsa de cemento cuesta 10000 pesos", "problemas_materiales"),
        
        # Necesidades expresadas
        ("Necesitan más ingresos para alimentos y medicación básica", "necesidades"),
        ("Requieren acompañante para labores diarias y emergencias", "necesidades_sociales"),
        ("Necesitan mejoras en la vivienda para condiciones dignas", "necesidades_vivienda"),
        ("Requieren atención médica regular y medicamentos para diabetes", "necesidades_salud"),
        
        # Contexto cubano específico
        ("Contexto Cuba: Medicamentos escasos en farmacias estatales, disponibles a altos precios en MLC", "contexto_cuba"),
        ("Sistema de salud gratuito pero con limitaciones de recursos y medicamentos", "sistema_salud"),
        ("Red de apoyo: CDR, trabajadora social, pero con cobertura limitada", "red_apoyo"),
    ]
    
    # Añadir datos iniciales
    for content, category in initial_data:
        await rag_system.add_knowledge_chunk(
            content=content,
            category=category,
            metadata={
                "fuente": "inicializacion_sistema",
                "fecha": datetime.now().isoformat(),
                "version": "1.0"
            }
        )
    
    print(f"✅ Sistema inicializado con {len(initial_data)} chunks de conocimiento")
    print("📊 Categorías cargadas:", set([cat for _, cat in initial_data]))
    
    # Probar el sistema
    test_query = "¿Cuál es la situación de Pablo y Ana María?"
    print(f"\n🧪 Probando sistema con pregunta: '{test_query}'")
    
    result = await rag_system.generate_response(test_query)
    print(f"\n📝 Respuesta del sistema:\n{result['response'][:500]}...")
    
    return True

if name == "main":
    asyncio.run(initialize_system())
