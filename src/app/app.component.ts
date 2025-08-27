import { Component, OnInit } from '@angular/core';
import { RecursiveCharacterTextSplitter } from 'langchain/text_splitter';
import { createClient } from '@supabase/supabase-js';
import { SupabaseVectorStore } from '@langchain/community/vectorstores/supabase';
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
import { PromptTemplate } from '@langchain/core/prompts';
import { StringOutputParser } from '@langchain/core/output_parsers';
import {
  RunnablePassthrough,
  RunnableSequence,
} from '@langchain/core/runnables';
import { environment } from '../environment/environment';

@Component({
  selector: 'app-root',
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  public openAIApiKey = environment.openAIApiKey;

  ngOnInit(): void {}

  onSubmit(e: Event) {
    e.preventDefault();
    this.progressConversation();
  }

  async progressConversation() {
    const embeddings = new OpenAIEmbeddings({
      openAIApiKey: this.openAIApiKey,
    });
    const supaBaseApiKey = environment.supaBaseApiKey;
    const supaBaseUrl = environment.supaBaseUrl;
    const client = createClient(supaBaseUrl, supaBaseApiKey);

    const vectorStore = new SupabaseVectorStore(embeddings, {
      client,
      tableName: 'documents',
      queryName: 'match_documents',
    });

    const retriever = vectorStore.asRetriever();

    const llm = new ChatOpenAI({
      openAIApiKey: this.openAIApiKey,
    });
    const standaloneQuestionTemplate =
      'Given a question, convert it to a standalone question. question: {question} standalone question:';
    const standaloneQuestionPrompt = PromptTemplate.fromTemplate(
      standaloneQuestionTemplate
    );
    const answerTemplate = `You are helpful and enthusiastic support bot who can answer a given question about Scrimba based on the context provided.
    Try to find the answer in the context. If you really don't know the answer, say "I'm sorry, I don't know the answer to that."
    And direct the questioner to email help@scrimba.com. Don't try to make up an answer.
    Always speak as if you were chatting to a friend.
    context: {context}
    question: {question}
    answer:`;

    const answerPrompt = PromptTemplate.fromTemplate(answerTemplate);

    const standaloneQuestionChain = standaloneQuestionPrompt
      .pipe(llm)
      .pipe(new StringOutputParser());

    const retrieverChain = RunnableSequence.from([
      (prevResult) => prevResult.standalone_question,
      retriever,
      this.combineDocument,
    ]);
    const answerChain = answerPrompt.pipe(llm).pipe(new StringOutputParser());

    const chain = RunnableSequence.from([
      {
        standalone_question: standaloneQuestionChain,
        original_input: new RunnablePassthrough(),
      },
      {
        context: retrieverChain,
        question: ({ original_input }) => original_input.question,
      },
      answerChain,
    ]);
    const response = await chain.invoke({
      question:
        'What are the technical requirement for running Scrimba? I only have a very old laptop which is not that powerful.',
    });
    console.log(response);
  }

  combineDocument(docs: any) {
    return docs.map((doc: any) => doc.page);
  }
}
