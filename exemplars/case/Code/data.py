# coding: utf-8

import subprocess as sb
import numpy as np
import pandas as pd
import os

import utils

####################################################
## DATA GENERATION/LOADING                        ##
####################################################

data_list = ["linear", "logistic", "classic"]
simulated_list = {
	"linear": (lambda x, theta : np.dot(np.transpose(x), theta)), 
	"logistic": (lambda x, theta : 1/(1+np.exp(-np.dot(x.T, theta)))),
}

## build ith canonical vector from R^b
def e(i, b):
	assert i <= b
	e_i = [0]*b
	e_i[i-1] = 1
	return np.matrix([e_i]).T

def import_df(fname):
	df = pd.read_csv(fname)
	df.index = list(map(str, df[df.columns[0]]))
	df = df.loc[~df.index.duplicated()]
	df = df.drop(columns=[df.columns[0]])
	return df

def same_order_df(ids, df_list, axis_list):
	assert len(df_list) == len(axis_list)
	ids_ = list([idx for idx in ids if all([idx in df.columns for df in df_list])])
	assert len(ids_) > 0
	df_res_list = [None]*len(df_list)
	for sdf, df in enumerate(df_list):
		assert axis_list[sdf] in range(2)
		if (axis_list[sdf] == 0):
			df_res_list[sdf] = df.loc[ids_]
		else:
			df_res_list[sdf] = df[ids_]
	return df_res_list

#' @param args Python dictionary of strings
#' @param folder_path Python character string
#' @param normalized Python bool
def create_scores_features(args, folder_path, normalized=False):
	'''Compute/retrieve feature matrix + normalized, if @normalized set to True, "oracle" scores from DR data @data'''
	data = args.data
	#assert utils.is_of_type(data, "str")
	#assert utils.is_of_type(normalized, "bool")
	#################################
	## Using drug repurposing data ##
	#################################
	if (not (data in data_list)):
		assert not (utils.is_of_type(data, "NoneType"))
		if data == "boolq":
			import pandas as pd
			from sentence_transformers import SentenceTransformer

			# Load BoolQ CSV file
			boolq_file_path = "/home/anurag/exemplers/sidh/boolq_first2000.csv"
			sample_data = pd.read_csv(boolq_file_path)

			# Combine question and passage with a separator
			texts = [q + " | " + p for q, p in zip(sample_data["question"], sample_data["passage"])]

			# Load Sentence-BERT model for embeddings
			model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

			# Generate embeddings
			X = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
			X = np.matrix(X).T  # Transpose to shape N x K

			# Map boolean answers 'true'/'false' or True/False to float scores
			# Assuming 'answer' column is boolean or string with 'true'/'false'
			def map_answer(x):
				if isinstance(x, str):
					return 1.0 if x.lower() == 'true' else 0.0
				else:
					return 1.0 if x else 0.0

			scores = list(sample_data['answer'].apply(map_answer))

			# Create example names (IDs)
			names = [f"boolq_{i}" for i in range(len(sample_data))]

			# Assemble the dataframe dict
			df_di = {"X": pd.DataFrame(X, columns=names), "S": None, "names": names}
		
		elif data == "qqp":
			import pandas as pd
			from sentence_transformers import SentenceTransformer

			qqp_file_path = "/home/anurag/exemplers/sidh/qqp_first2000.csv"
			sample_data = pd.read_csv(qqp_file_path)

			# Use columns "text1", "text2", and "label"
			texts = [str(q1) + " | " + str(q2) for q1, q2 in zip(sample_data["text1"], sample_data["text2"])]

			# Load Sentence-BERT model for embeddings
			model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

			# Generate embeddings
			X = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
			X = np.matrix(X).T  # Transpose to shape N x K

			# Map label (1->1.0, 0->0.0)
			scores = [float(x) for x in sample_data['label']]

			# Create example names (IDs)
			names = [f"qqp_{i}" for i in range(len(sample_data))]

			# Assemble the dataframe dict
			df_di = {"X": pd.DataFrame(X, columns=names), "S": None, "names": names}
			
		elif data == "agnews":
			import pandas as pd
			from sentence_transformers import SentenceTransformer

			agnews_file_path = "/home/anurag/exemplers/sidh/agnews_first2000.csv"
			sample_data = pd.read_csv(agnews_file_path)

			texts = [str(t) for t in sample_data["text"]]
			model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
			X = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
			X = np.matrix(X).T

			scores = [float(l) for l in sample_data["label"]]
			names = [f"agnews_{i}" for i in range(len(sample_data))]
			df_di = {"X": pd.DataFrame(X, columns=names), "S": None, "names": names}


	#################################
	## "Classic" linear bandit     ##
	#################################
	elif (data == "classic"):
		#assert utils.is_of_type(args.omega, "float")
		print(("Omega = " + str(round(args.omega, 3))))
		assert args.small_K and args.m and args.omega
		if (args.problem == "bernouilli"):
			assert np.cos(args.omega) >= 0
		## canonical base in R^(K-1), modification from case m=1
		## arms 1, ..., m have rewards == 1
		## arm m+1 has reward cos(omega)
		## arm m+2, ..., K have rewards == 0
		m, K, N, omega = args.m, args.small_K, args.small_K-1, args.omega
		assert m < N
		X = np.matrix(np.eye(N, K))
		X[0,:m] = 1
		X[:,(m+1):] = X[:,m:(K-1)]
		X[:,m] = np.cos(omega)*e(1, N)+np.sin(omega)*e(m+1, N)
		theta = e(1, N)
		scores = simulated_list["linear"](X, theta).flatten().tolist()[0]
	#################################
	## Using simulated data        ##
	#################################
	## same setting than the one where complexity constants are compared
	elif (data in list(simulated_list.keys())):
		max_it_gen = 500
		assert args.small_K
		assert args.small_N
		N, K = args.small_N, args.small_K
		matrix_file = folder_path+"generated_matrix_N="+str(N)+"_K="+str(K)+".csv"
		if (not os.path.exists(matrix_file)):
			done = False
			it = 0
			while (not done and it < max_it_gen):
				## Normalizing the feature matrix
				X = np.matrix(np.random.normal(0, args.vr, (N, K)))
				X /= np.linalg.norm(X, 2)
				done = (np.linalg.matrix_rank(X) >= K)
				it += 1
			if (it == max_it_gen):
				print(("Det value: "+str(np.linalg.det(np.dot(X.T, X)))))
				print("Got unlucky...")
			np.savetxt(matrix_file, X)
		else:
			X = np.matrix(np.loadtxt(matrix_file), dtype=float)
		theta = e(1, N)
		scores = simulated_list[data](X, theta).flatten().tolist()[0]
	else:
		print("Data type not found!")
		raise ValueError
	if (not data in list(simulated_list.keys())):
		## Linear regression to find the "true" theta
		theta = np.linalg.pinv(X.dot(X.T)).dot(X.dot(np.array(scores).T).T)
		## residual np.linalg.norm(X.T.dot(theta)-scores, 2)
		theta_file = folder_path+data+"_theta_K="+str(args.small_K)+".csv"
		np.savetxt(theta_file, theta)
	if (data in data_list):
		names = None
		df_di = {}
	assert theta.size == np.shape(X)[0]
	if (data in list(simulated_list.keys()) or data in ["classic"]):
		assert len(scores) == args.small_K 
	## If Bernouilli arms: means must belong to [0,1]
	if (args.problem == "bernouilli" and data in list(simulated_list.keys()) and data != "classic"):
		X = np.matrix(np.random.normal(0.5, 0.5, (args.small_N, args.small_K)))
		X /= np.linalg.norm(X, 2)
		theta = np.matrix(np.random.normal(0.5, 0.5, (args.small_N, 1)))
		theta /= np.linalg.norm(theta, 2)
		scores = list(map(float, theta.T.dot(X).tolist()[0]))
		assert np.all(np.array(scores) >= 0) and np.all(np.array(scores) <= 1)
	if (data == "linear"):
		## Print Boolean test on complexity constants
		from compare_complexity_constants import compute_H_UGapE, compute_H_optimized_LinGapE
		H_LinGapE = compute_H_optimized_LinGapE(theta, X, args.epsilon, args.m)
		H_UGapE = compute_H_UGapE(theta, X, args.epsilon, args.m)
		print(("Is H_LinGapE < 2*H_UGapE? : "+str(H_LinGapE < 2*H_UGapE)))
		with open(folder_path+data+"_boolean_test_UGapE_LinGapE_"+data+"N="+str(N)+"_K="+str(K)+"_m="+str(args.m)+".txt", "w+") as f:
			s_ = ["H_LinGapE = "+str(H_LinGapE)]
			s_.append("H_UGapE = "+str(H_UGapE))
			s_.append("Is H_LinGapE < 2*H_UGapE? : "+str(H_LinGapE < 2*H_UGapE))
			f.write("\n".join(s_))
	return X, scores, theta, names, df_di
