# Modelo preditivo do tempo de corrida:
# O objetivo é construir, treinar e testar um modelo que preveja o tempo necessário de um corredor 
# de rua pra correr uma certa distância, usando essa distância como dado de entrada

# DeepLearning:
# Tipo avançado de IA que aprende reconhecendo padrões complexos utilizando redes neurais, inspirando-se no cérebro humano.
# Oferece grande potencial de inovação na tecnologia e impacto social.

import torch
import torch.nn as nn # Responsável por estruturar a rede
import torch.optim as optim # Responsável por ajustar e melhorar o modelo



#Preparação de dados:
#  No X, traz os dados para o modelo aprender;
#  No Y, os resultados esperados para o modelo prever.
#  Depois da inserção de dados em X e Y, construimos a rede neural, criando estruturas com camadass que vão permitir que os dados sejam processados na entrada
#  e que sejam aplicadas algumas funções de ativação para rede aprender padrões complexos.

X = torch.tensor([[5.0],[10.0],[10.0],[5.0],[10.0],
                  [5.0],[10.0],[10.0],[5.0],[10.0],
                  [5.0],[10.0],[10.0],[5.0],[10.0],
                  [5.0],[10.0],[10.0],[5.0],[10.0]],dtype = torch.float32)

Y = torch.tensor([[30.5],[63.0],[67.0],[29.0],[62.0],
                  [30.5],[63.0],[67.0],[29.0],[62.0],
                  [30.5],[63.0],[67.0],[29.0],[62.0],
                  [30.5],[63.0],[67.0],[29.0],[62.0]],dtype = torch.float32)


#Função para construir a rede neural e treiná-la:

class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        #Atualizando para aceitar apenas 1 valor de entrada, pois agora temos apenas a distância.
        self.fc1 = nn.Linear(1,5)
        self.fc2 = nn.Linear(5,1)
        
    def forward(self,x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
model = Net()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(),lr=0.01)

# Treinando a rede através da construção de loop, atravé do For:
# Nesse Loop, a rede faz previsões e calcula o quanto que esssas previsões estão erradas (Perda).

for epoch in range (1000):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, Y)
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 99:
        print(f'Epoch {epoch+1}, Loss: {loss.item()}')

# A partir da perda, ocorre o ajuste de pesos para que as previsões fiquem melhores.

# Previsão de quanto tempo o corredor demoraria para fazer uma distância de 10km:

with torch.no_grad():
    predicted = model(torch.tensor([[10.0]], dtype=torch.float32))
    print(f'Previsão de tempo de conslusão: {predicted.item()} minutos')


# Observa-se oos valores da função de perda para entender como o modelo está se saindo.
# Se a perda diminui, o modelo está prevendo melhor, através do resultado do Epoch (passada completa pelos dados de treinamento), 
# até a perda tornar-se constante com os dados atualmente inseridos(processo esse chamado de Convergência, quando o modelo se ajusta aos dados de treinamento).
# Como resultado do teste, nota-se que modelo já atingiu o máximo de seu potencial, neste caso.
# Para rodar o teste : python run.py
# Pode-se adicionar novas camadas de neurônios para aumentar a capacidade de aprendizagem de padrões complexos,
# modificar taxas de aprendizados ou experimentar diferentes algorítmos de otimização, inserir mais dados para melhor 
# aprendizado do modelo e generalizar para novas situações.

