# Modelo preditivo de solubilidade:
    
# Treinar a máquina para identificar se um composto é solúvel em água ou não
# 1 - Solúvel / Polar
# 0 - Não solúvel / Não Polar

from sklearn.svm import LinearSVC

composto1 = [1,1,1]
composto2 = [0,0,0]
composto3 = [1,0,1]
composto4 = [0,1,0]
composto5 = [1,1,0]
composto6 = [0,0,1]

dados_treino = [composto1, composto2, composto3, composto4, composto5, composto6]
rotulos_treino = ['S','N','S','N','S','S']


# Começando a aprender, baseado nas informações passadas:
modelo = LinearSVC()
modelo.fit(dados_treino, rotulos_treino)


# Testando o aprendizado da máquina...
# Neste caso, nenhum dos testes são iguais aos compostos de treino:

teste1 = [1,0,0]
teste2 = [0,1,1]
teste3 = [1,0,1]

# Quando se treina o algorítimo não é necessário passar todas as informações,
# apenas algumas, para que ele consiga identificar o padrão e aprender.

#Previsão:
dados_teste = [teste1, teste2, teste3]
previsoes = modelo.predict(dados_teste)

mapeamento_previsoes = {'S': 'Solúvel', 'N': 'Não Solúvel'}

print ("Previsões do modelo para os compostos testados:",previsoes)
for i, previsao in enumerate(previsoes):
    print (f'o composto {i+1} pode ser considerado {mapeamento_previsoes[previsao]}')

